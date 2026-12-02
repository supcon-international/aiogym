"""three_tank episodes, benchmarks, and Scenario definition."""
from __future__ import annotations

import numpy as np

from aiogym.core.contracts import ControllerPresets, Scenario
from aiogym.core.specs import Benchmark, EpisodeSpec, Reward
from aiogym.scenarios._episodes import boundary_episode, forward_preroll
from aiogym.scenarios._metrics import (
    REGULATION_SUCCESS_CRITERION,
    regulation_episode_metrics as _base_regulation_episode_metrics,
)

from .model import TRACKING_ERROR_SCALES, ThreeTankModel


def regulation_episode_metrics(env, episode):
    return _base_regulation_episode_metrics(
        env,
        episode,
        output_scale=TRACKING_ERROR_SCALES,
    )


def disturbance_rejection_episode_metrics(env, episode):
    metrics = regulation_episode_metrics(env, episode)
    for name in ("disturbance_iae", "disturbance_ise", "recovery_time"):
        metrics.pop(name, None)
    return metrics


_TRACKING_LEVEL_RANGE_M = (0.125, 0.4)
_TRACKING_FLOW_RANGE_M3S = (3.0 / 60000.0, 8.0 / 60000.0)
_TRACKING_ACTION_RANGE = (0.02, 0.85)
_MINIMUM_LEVEL_MOVE_M = 0.05
_BOUNDARY_LEVEL_RANGE_FRACTION = (0.82, 0.848)
_MAXIMUM_SAMPLING_ATTEMPTS = 100
_TRACKING_HORIZON = 600
_BYPASS_OPEN_STEP_RANGE = (30, 90)
_BYPASS_DURATION_STEPS = 360
_BOUNDARY_HORIZON = 600


def make_default_episode(model) -> EpisodeSpec:
    return BENCHMARKS["tracking"].make_episode(model, 0)


def _sample_tracking_equilibria(model, rng):
    for _attempt in range(_MAXIMUM_SAMPLING_ATTEMPTS):
        flow = float(rng.uniform(*_TRACKING_FLOW_RANGE_M3S))
        start_levels = rng.uniform(*_TRACKING_LEVEL_RANGE_M, size=3)
        target_levels = np.empty(3, dtype=float)
        for index, start_level in enumerate(start_levels):
            directions = []
            downward_limit = start_level - _TRACKING_LEVEL_RANGE_M[0]
            upward_limit = _TRACKING_LEVEL_RANGE_M[1] - start_level
            if downward_limit >= _MINIMUM_LEVEL_MOVE_M:
                directions.append((-1.0, downward_limit))
            if upward_limit >= _MINIMUM_LEVEL_MOVE_M:
                directions.append((1.0, upward_limit))
            direction, limit = directions[int(rng.integers(len(directions)))]
            target_levels[index] = start_level + direction * float(
                rng.uniform(_MINIMUM_LEVEL_MOVE_M, limit)
            )
        start = _sampled_tracking_equilibrium(
            model,
            levels=start_levels,
            flow=flow,
        )
        target = _sampled_tracking_equilibrium(
            model,
            levels=target_levels,
            flow=flow,
        )
        if start is not None and target is not None:
            return start, target
    raise ValueError(
        "could not sample feasible Three-Tank tracking equilibria within "
        f"{_MAXIMUM_SAMPLING_ATTEMPTS} attempts"
    )


def _sampled_tracking_equilibrium(model, *, levels, flow):
    result = model.nominal_steady_state(
        levels=levels,
        flow=flow,
    )
    action = np.asarray(result["action"], dtype=float)
    lower, upper = _TRACKING_ACTION_RANGE
    if not result["feasible"] or np.any(action < lower) or np.any(action > upper):
        return None
    return result


def _tracking_episode(model, rng) -> EpisodeSpec:
    start, target = _sample_tracking_equilibria(model, rng)
    return EpisodeSpec(
        initial_state=tuple(start["state"]),
        initial_action=tuple(start["action"]),
        reference=tuple(target["y_sp"]),
        horizon=_TRACKING_HORIZON,
        disturbances=model.default_disturbances(),
    )


def _sample_bypass_schedule(rng):
    bypass_mode = int(rng.integers(10))
    bypass_names = ("bv12_open", "bv23_open", "bv34_open")
    if bypass_mode < 3:
        active_names = (bypass_names[int(rng.integers(len(bypass_names)))],)
    elif bypass_mode < 7:
        omitted_index = int(rng.integers(len(bypass_names)))
        active_names = tuple(
            name for index, name in enumerate(bypass_names) if index != omitted_index
        )
    else:
        active_names = bypass_names
    bypass_open_step = int(
        rng.integers(
            _BYPASS_OPEN_STEP_RANGE[0],
            _BYPASS_OPEN_STEP_RANGE[1] + 1,
        )
    )
    bypass_close_step = bypass_open_step + _BYPASS_DURATION_STEPS
    return {
        bypass_open_step: {name: 1.0 for name in active_names},
        bypass_close_step: {name: 0.0 for name in active_names},
    }


def _disturbance_episode(model, rng) -> EpisodeSpec:
    start, target = _sample_tracking_equilibria(model, rng)
    return EpisodeSpec(
        initial_state=tuple(start["state"]),
        initial_action=tuple(start["action"]),
        reference=tuple(target["y_sp"]),
        horizon=_TRACKING_HORIZON,
        disturbances=model.default_disturbances(),
        disturbance_schedule=_sample_bypass_schedule(rng),
    )


def _boundary_episode(model, rng) -> EpisodeSpec:
    return boundary_episode(model, _sample_boundary_preroll(model, rng), horizon=_BOUNDARY_HORIZON)


def _sample_boundary_preroll(model, rng):
    maximum = np.asarray(model.parameter("height_max"), dtype=float)
    tank = int(rng.integers(3))
    target = float(rng.uniform(*_BOUNDARY_LEVEL_RANGE_FRACTION)) * maximum[tank]
    low = rng.uniform(0.03, 0.07, size=3)
    transfer = rng.uniform(0.38, 0.42, size=2)
    commands = (
        (1.0, *low),
        (1.0, transfer[0], low[1], low[2]),
        (1.0, transfer[0], transfer[1], low[2]),
    )
    return forward_preroll(
        model,
        command=commands[tank],
        reached=lambda state: float(state[tank]) >= target,
        control_dt=1.0,
        maximum_steps=500,
    )


def sample_training_episode(
    model, rng, reward_id, boundary: bool
) -> tuple[EpisodeSpec, str]:
    if reward_id != "regulation":
        raise ValueError(f"unsupported Three-Tank training reward {reward_id!r}")
    defaults = model.default_disturbances()
    start, target = _sample_tracking_equilibria(model, rng)
    if boundary:
        boundary_case = _sample_boundary_preroll(model, rng)
        episode = EpisodeSpec(
            initial_state=boundary_case["state"],
            initial_action=boundary_case["action"],
            reference=tuple(target["y_sp"]),
            horizon=_TRACKING_HORIZON,
            disturbances=defaults,
        )
    else:
        episode = EpisodeSpec(
            initial_state=tuple(start["state"]),
            initial_action=tuple(start["action"]),
            reference=tuple(target["y_sp"]),
            horizon=_TRACKING_HORIZON,
            disturbances=defaults,
        )
    return episode, "boundary-prerun" if boundary else "interior"


def sample_training_disturbance(model, rng):
    del model
    return _sample_bypass_schedule(rng)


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
        horizon=_TRACKING_HORIZON,
        reward_id="regulation",
        episode_factory=_disturbance_episode,
        metric_function=disturbance_rejection_episode_metrics,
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
_REGULATION_ERROR_SCALES = np.asarray(TRACKING_ERROR_SCALES, dtype=float)
_EARLY_TERMINATION_COST_RATE = 2.0
_ACTION_SLEW_COST_RATE = 1.0


def _three_tank_regulation_reward(state, action, next_state, context):
    del state
    output = np.asarray(context["model"].outputs(next_state), dtype=float)
    reference = np.asarray(context["reference"], dtype=float)
    tracking_rate = float(
        np.mean(((output - reference) / _REGULATION_ERROR_SCALES) ** 2)
    )
    dt = float(context["control_dt"])
    tracking_cost = dt * tracking_rate
    applied_action = np.asarray(action, dtype=float)
    previous_applied_action = np.asarray(
        context["previous_applied_action"], dtype=float
    )
    slew_cost = (
        dt
        * _ACTION_SLEW_COST_RATE
        * float(np.mean((applied_action - previous_applied_action) ** 2))
    )
    early_termination_cost = 0.0
    if any(float(value) > 0.0 for value in context["constraint_costs"].values()):
        remaining_steps = (
            int(context["episode"].horizon) - int(context["step_index"]) - 1
        )
        if remaining_steps < 0:
            raise ValueError("termination step exceeds the episode horizon")
        early_termination_cost = _EARLY_TERMINATION_COST_RATE * remaining_steps * dt
    return -tracking_cost - slew_cost - early_termination_cost, {
        "tracking_error": -tracking_cost,
        "early_termination": -early_termination_cost,
        "slew": -slew_cost,
        "effort": 0.0,
    }


def _pid_terms(
    *,
    hydraulic_kp_scale=1.0,
    hydraulic_ki_scale=0.0,
):
    rows = [
        ("pump_P101", "tank_1_level", 4.0),
        ("valve_V12", "tank_1_level", -3.0),
        ("valve_V12", "tank_2_level", 3.0),
        ("valve_V23", "tank_2_level", -3.0),
        ("valve_V23", "tank_3_level", 3.0),
        ("valve_V34", "tank_3_level", -3.0),
    ]
    return [
        {
            "actuator": actuator,
            "output": output,
            "kp": gain * hydraulic_kp_scale,
            "ki": gain * hydraulic_ki_scale,
            "kd": 0.0,
        }
        for actuator, output, gain in rows
    ]


_PID = {
    "matrix_terms": _pid_terms(
        hydraulic_kp_scale=8.0,
        hydraulic_ki_scale=0.02,
    ),
}
_MPC = {
    "prediction_horizon": 20,
    "cv_scale": list(TRACKING_ERROR_SCALES),
    "move_supp": [5.0, 5.0, 5.0, 5.0],
    "steady_input_weight": [0.5, 0.5, 0.5, 0.5],
    "q_y": 1.0,
}


SCENARIO = Scenario(
    id="three_tank",
    make_model=ThreeTankModel,
    control_dt=1.0,
    make_default_episode=make_default_episode,
    sample_training_episode=sample_training_episode,
    sample_training_disturbance=sample_training_disturbance,
    benchmarks=BENCHMARKS,
    rewards={
        "regulation": Reward(
            id="regulation",
            success_criterion=REGULATION_SUCCESS_CRITERION,
            function=_three_tank_regulation_reward,
            episode_metric_function=regulation_episode_metrics,
            primary_metric="return",
            metric_direction="maximize",
            safety_violation_penalty=100.0,
        ),
    },
    default_reward="regulation",
    controller_config=ControllerPresets({"pid": _PID, "mpc": _MPC}, reward="regulation"),
)
__all__ = [
    "SCENARIO",
    "ThreeTankModel",
]
