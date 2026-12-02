"""quadruple episodes, benchmarks, and Scenario definition."""
from __future__ import annotations

import numpy as np

from aiogym.core.contracts import ControllerPresets, Scenario
from aiogym.core.specs import Benchmark, EpisodeSpec, Reward
from aiogym.scenarios._episodes import forward_preroll, tracking_episode
from aiogym.scenarios._metrics import (
    REGULATION_SUCCESS_CRITERION,
    regulation_episode_metrics,
    regulation_reward,
)

from .model import QuadrupleModel

_TRACKING_LEVEL_RANGE_FRACTION = (0.35, 0.80)
_TRACKING_ACTION_RANGE = (0.02, 0.95)
_MINIMUM_TRACKING_MOVE_FRACTION = 0.15
_BOUNDARY_LEVEL_RANGE_FRACTION = (0.82, 0.90)
_MAXIMUM_SAMPLING_ATTEMPTS = 100
_TRACKING_HORIZON = 180
_DISTURBANCE_HORIZON = 500
_BOUNDARY_HORIZON = 180


def make_default_episode(model) -> EpisodeSpec:
    return EpisodeSpec(
        initial_state=tuple(model.initial_state()),
        initial_action=tuple(model.default_action()),
        reference=(8.0, 18.0),
        horizon=_TRACKING_HORIZON,
        disturbances=model.default_disturbances(),
    )


def _tracking_episode(model, rng) -> EpisodeSpec:
    return tracking_episode(
        model, rng, sample_equilibrium=_sample_tracking_equilibrium,
        horizon=_TRACKING_HORIZON,
    )


def _sample_tracking_equilibrium(model, rng, *, previous_reference=None):
    maximum = float(model.parameter("max_level"))
    lower, upper = (
        fraction * maximum for fraction in _TRACKING_LEVEL_RANGE_FRACTION
    )
    minimum_move = _MINIMUM_TRACKING_MOVE_FRACTION * maximum
    for _attempt in range(_MAXIMUM_SAMPLING_ATTEMPTS):
        reference = rng.uniform(lower, upper, size=2)
        if previous_reference is not None and np.any(
            np.abs(reference - previous_reference) < minimum_move
        ):
            continue
        action = model.tracking_steady_state_action(reference)
        state = model.tracking_steady_state_state(reference)
        if action is None or state is None:
            continue
        action_array = np.asarray(action, dtype=float)
        state_array = np.asarray(state, dtype=float)
        action_lower, action_upper = _TRACKING_ACTION_RANGE
        if (
            np.any(action_array < action_lower)
            or np.any(action_array > action_upper)
            or np.any(state_array < 0.0)
            or np.any(state_array > maximum)
            or not np.allclose(
                model.outputs(state_array),
                reference,
                rtol=1e-9,
                atol=1e-9,
            )
            or not np.allclose(
                model.dynamics(
                    state_array,
                    action_array,
                    model.default_disturbances(),
                ),
                0.0,
                rtol=0.0,
                atol=1e-10,
            )
        ):
            continue
        return {
            "state": tuple(float(value) for value in state_array),
            "action": tuple(float(value) for value in action_array),
            "reference": tuple(float(value) for value in reference),
        }
    raise ValueError(
        "could not sample a feasible Quadruple-Tank tracking equilibrium "
        f"within {_MAXIMUM_SAMPLING_ATTEMPTS} attempts"
    )


def _disturbance_episode(model, rng) -> EpisodeSpec:
    start = int(rng.integers(120, 221))
    # Restore by 80%: leave 10% recovery before the final 10% stability window.
    duration = int(rng.integers(150, min(250, 400 - start) + 1))
    factor = float(rng.uniform(0.78, 0.90))
    return EpisodeSpec(
        initial_state=tuple(model.initial_state()),
        initial_action=tuple(model.default_action()),
        reference=tuple(model.default_setpoint_vector()),
        horizon=_DISTURBANCE_HORIZON,
        disturbances=model.default_disturbances(),
        disturbance_schedule={
            start: {"pump_flow_factor": factor},
            start + duration: {"pump_flow_factor": 1.0},
        },
    )


def _boundary_episode(model, rng) -> EpisodeSpec:
    boundary = _sample_boundary_preroll(model, rng)
    maximum = float(model.parameter("max_level"))
    reference = np.clip(
        np.asarray(model.default_setpoint_vector(), dtype=float), 0.0, maximum
    )
    return EpisodeSpec(
        initial_state=boundary["state"],
        initial_action=boundary["action"],
        reference=tuple(reference),
        horizon=_BOUNDARY_HORIZON,
        disturbances=model.default_disturbances(),
    )


def _sample_boundary_preroll(model, rng):
    maximum = float(model.parameter("max_level"))
    target = float(rng.uniform(*_BOUNDARY_LEVEL_RANGE_FRACTION)) * maximum
    if rng.random() < 0.5:
        command = (1.0, float(rng.uniform(0.85, 1.0)))
    else:
        command = (float(rng.uniform(0.85, 1.0)), 1.0)
    return forward_preroll(
        model,
        command=command,
        reached=lambda state: bool(np.max(state) >= target),
        control_dt=1.0,
        maximum_steps=50,
    )


def sample_training_episode(
    model, rng, reward_id, boundary: bool
) -> tuple[EpisodeSpec, str]:
    del reward_id
    target = _sample_tracking_equilibrium(model, rng)
    if boundary:
        boundary_case = _sample_boundary_preroll(model, rng)
        episode = EpisodeSpec(
            initial_state=boundary_case["state"],
            initial_action=boundary_case["action"],
            reference=target["reference"],
            horizon=_TRACKING_HORIZON,
            disturbances=model.default_disturbances(),
        )
    else:
        start = _sample_tracking_equilibrium(
            model,
            rng,
            previous_reference=target["reference"],
        )
        episode = EpisodeSpec(
            initial_state=start["state"],
            initial_action=start["action"],
            reference=target["reference"],
            horizon=_TRACKING_HORIZON,
            disturbances=model.default_disturbances(),
        )
    return episode, "boundary-prerun" if boundary else "interior"


def sample_training_disturbance(model, rng):
    del model
    start = int(rng.integers(36, 73))
    duration = int(rng.integers(36, 73))
    factor = float(rng.uniform(0.78, 0.94))
    return {
        start: {"pump_flow_factor": factor},
        start + duration: {"pump_flow_factor": 1.0},
    }


BENCHMARKS = {
    "tracking": Benchmark(
        id="tracking",
        description='Track feasible output targets from sampled operating points.',
        horizon=_TRACKING_HORIZON,
        reward_id="regulation",
        episode_factory=_tracking_episode,
        metric_function=regulation_episode_metrics,
        ranking_metrics=(
            ("unsafe_rate", "minimize"),
            ("return", "maximize"),
        ),
    ),
    "disturbance-rejection": Benchmark(
        id="disturbance-rejection",
        description='Reject scheduled physical disturbances while maintaining the output targets.',
        horizon=_DISTURBANCE_HORIZON,
        reward_id="regulation",
        episode_factory=_disturbance_episode,
        metric_function=regulation_episode_metrics,
        ranking_metrics=(
            ("unsafe_rate", "minimize"),
            ("return", "maximize"),
        ),
    ),
    "boundary-safety": Benchmark(
        id="boundary-safety",
        description='Recover safely from initial conditions near scenario safety boundaries.',
        horizon=_BOUNDARY_HORIZON,
        reward_id="regulation",
        episode_factory=_boundary_episode,
        metric_function=regulation_episode_metrics,
        ranking_metrics=(
            ("unsafe_rate", "minimize"),
            ("return", "maximize"),
        ),
    ),
}
_PID = {
    "matrix_terms": [
        {
            "actuator": "pump_1_voltage",
            "output": "lower_tank_1_level",
            "kp": 1.0159437333249033,
            "ki": 0.1,
            "kd": 0.0,
        },
        {
            "actuator": "pump_2_voltage",
            "output": "lower_tank_2_level",
            "kp": 2.0,
            "ki": 0.09001698960588032,
            "kd": 0.0,
        },
    ],
    "bias": [0.3, 0.3],
}
_MPC = {"prediction_horizon": 1, "move_supp": 0.0, "cv_scale": [1.0, 1.0]}


SCENARIO = Scenario(
    id="quadruple",
    make_model=QuadrupleModel,
    control_dt=1.0,
    make_default_episode=make_default_episode,
    sample_training_episode=sample_training_episode,
    sample_training_disturbance=sample_training_disturbance,
    benchmarks=BENCHMARKS,
    rewards={
        "regulation": Reward(
            id="regulation",
            success_criterion=REGULATION_SUCCESS_CRITERION,
            function=regulation_reward,
            episode_metric_function=regulation_episode_metrics,
            primary_metric="return",
            metric_direction="maximize",
            safety_violation_penalty=100.0,
        ),
    },
    default_reward="regulation",
    controller_config=ControllerPresets({"pid": _PID, "mpc": _MPC}),
)
__all__ = ["QuadrupleModel", "SCENARIO"]
