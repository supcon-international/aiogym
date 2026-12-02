"""extraction episodes, benchmarks, and Scenario definition."""
from __future__ import annotations

import numpy as np

from aiogym.core.contracts import ControllerPresets, Scenario
from aiogym.core.specs import Benchmark, EpisodeSpec, Reward
from aiogym.scenarios._episodes import boundary_episode, forward_preroll
from aiogym.scenarios._metrics import (
    REGULATION_SUCCESS_CRITERION,
    regulation_episode_metrics,
    regulation_reward,
)

from .model import ExtractionModel

_TRACKING_RANGE = (0.12, 0.44)
_MINIMUM_TRACKING_MOVE = 0.05
_TRACKING_ACTION_RANGE = (0.05, 0.95)
_BOUNDARY_CONCENTRATION_RANGE = (0.01, 0.04)
_MAXIMUM_SAMPLING_ATTEMPTS = 100
_TRACKING_HORIZON = 100
_DISTURBANCE_HORIZON = 580
_BOUNDARY_HORIZON = 100


def make_default_episode(model) -> EpisodeSpec:
    target_reference = (0.40,)
    if model.tracking_steady_state_action(target_reference) is None:
        raise ValueError("extraction default tracking target is infeasible")
    return EpisodeSpec(
        initial_state=tuple(model.initial_state()),
        initial_action=tuple(model.default_action()),
        reference=target_reference,
        horizon=_TRACKING_HORIZON,
        disturbances=model.default_disturbances(),
    )


def _tracking_episode(model, rng) -> EpisodeSpec:
    target = _sample_tracking_equilibrium(
        model,
        rng,
        previous_reference=tuple(model.default_setpoint_vector()),
    )
    return EpisodeSpec(
        initial_state=tuple(model.initial_state()),
        initial_action=tuple(model.default_action()),
        reference=target["reference"],
        horizon=_TRACKING_HORIZON,
        disturbances=model.default_disturbances(),
    )


def _sample_tracking_equilibrium(model, rng, *, previous_reference=None):
    for _attempt in range(_MAXIMUM_SAMPLING_ATTEMPTS):
        reference = np.asarray([rng.uniform(*_TRACKING_RANGE)], dtype=float)
        if previous_reference is not None and np.any(
            np.abs(reference - previous_reference) < _MINIMUM_TRACKING_MOVE
        ):
            continue
        action = model.tracking_steady_state_action(reference)
        state = model.tracking_steady_state_state(reference)
        if action is None or state is None:
            continue
        action_values = np.asarray(action, dtype=float)
        state_values = np.asarray(state, dtype=float)
        lower, upper = _TRACKING_ACTION_RANGE
        derivative = np.asarray(
            model.dynamics(state, action, model.default_disturbances()),
            dtype=float,
        )
        if (
            np.any(action_values < lower)
            or np.any(action_values > upper)
            or np.any(state_values < 0.0)
            or np.any(state_values > 1.0)
            or not np.allclose(model.outputs(state), reference, rtol=0.0, atol=1e-10)
            or not np.allclose(derivative, 0.0, rtol=0.0, atol=1e-10)
        ):
            continue
        return {
            "state": tuple(float(value) for value in state),
            "action": tuple(float(value) for value in action),
            "reference": tuple(float(value) for value in reference),
        }
    raise ValueError(
        "could not sample a feasible extraction tracking equilibrium within "
        f"{_MAXIMUM_SAMPLING_ATTEMPTS} attempts"
    )


def _disturbance_episode(model, rng) -> EpisodeSpec:
    defaults = model.default_disturbances()
    start = int(rng.integers(140, 241))
    # Restore by 80%: leave 10% recovery before the final 10% stability window.
    duration = int(rng.integers(200, min(320, 464 - start) + 1))
    return EpisodeSpec(
        initial_state=tuple(model.initial_state()),
        initial_action=tuple(model.default_action()),
        reference=tuple(model.default_setpoint_vector()),
        horizon=_DISTURBANCE_HORIZON,
        disturbances=defaults,
        disturbance_schedule={
            start: {
                "liquid_feed_concentration": float(rng.uniform(0.45, 0.75)),
                "gas_feed_concentration": float(rng.uniform(0.02, 0.09)),
                "mass_transfer_coefficient": float(rng.uniform(3.5, 6.5)),
            },
            start + duration: defaults,
        },
    )


def _boundary_episode(model, rng) -> EpisodeSpec:
    return boundary_episode(model, _sample_boundary_preroll(model, rng), horizon=_BOUNDARY_HORIZON)


def _sample_boundary_preroll(model, rng):
    target = float(rng.uniform(*_BOUNDARY_CONCENTRATION_RANGE))
    return forward_preroll(
        model,
        command=(0.0, float(rng.uniform(0.95, 1.0))),
        reached=lambda state: float(state[8]) <= target,
        control_dt=0.1,
        maximum_steps=100,
    )


def sample_training_episode(
    model, rng, reward_id, boundary: bool
) -> tuple[EpisodeSpec, str]:
    if reward_id != "regulation":
        raise ValueError(f"unsupported extraction training reward {reward_id!r}")
    target = _sample_tracking_equilibrium(
        model,
        rng,
        previous_reference=tuple(model.default_setpoint_vector()),
    )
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
        episode = EpisodeSpec(
            initial_state=tuple(model.initial_state()),
            initial_action=tuple(model.default_action()),
            reference=target["reference"],
            horizon=_TRACKING_HORIZON,
            disturbances=model.default_disturbances(),
        )
    return episode, "boundary-prerun" if boundary else "interior"


def sample_training_disturbance(model, rng):
    defaults = model.default_disturbances()
    start = int(rng.integers(23, 41))
    # Reserve recovery before the final 10% of the training episode.
    duration = int(rng.integers(33, min(53, 80 - start) + 1))
    return {
        start: {
            "liquid_feed_concentration": float(rng.uniform(0.45, 0.75)),
            "gas_feed_concentration": float(rng.uniform(0.02, 0.09)),
            "mass_transfer_coefficient": float(rng.uniform(3.5, 6.5)),
        },
        start + duration: defaults,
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
            "actuator": "liquid_feed_flow",
            "output": "stage_5_liquid_concentration",
            "kp": 1.0,
            "ki": 10.0,
            "kd": 0.0,
        },
        {
            "actuator": "gas_feed_flow",
            "output": "stage_5_liquid_concentration",
            "kp": 0.0,
            "ki": 0.0,
            "kd": 0.0,
        },
    ],
}
_MPC = {
    "prediction_horizon": 5,
    "move_supp": [0.05, 2.0],
    "steady_input_weight": [0.0, 0.0],
    "cv_scale": [0.45],
    "q_y": [1.0],
}


SCENARIO = Scenario(
    id="extraction",
    make_model=ExtractionModel,
    control_dt=0.1,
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
    controller_config=ControllerPresets({"pid": _PID, "mpc": _MPC}, reward="regulation"),
)
__all__ = ["SCENARIO"]
