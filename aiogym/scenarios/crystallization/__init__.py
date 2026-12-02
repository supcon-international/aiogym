"""crystallization episodes, benchmarks, and Scenario definition."""
from __future__ import annotations

import numpy as np

from aiogym.core.contracts import ControllerPresets, Scenario
from aiogym.core.specs import Benchmark, EpisodeSpec, Reward
from aiogym.scenarios._metrics import episode_trace

from .model import CrystallizationModel


QUALITY_TOLERANCES = (0.01, 0.07)  # CV; mean crystal size in um.
SUCCESS_CRITERION = (
    f"Safe full batch; endpoint |CV error| <= {QUALITY_TOLERANCES[0]:g} "
    f"and |mean size error| <= {QUALITY_TOLERANCES[1]:g} um."
)


def batch_quality_reward(state, action, next_state, context):
    del state, action
    cost = 0.0
    if context["step_index"] + 1 == context["episode"].horizon:
        model = context["model"]
        error = (np.asarray(model.outputs(next_state)) - context["reference"])
        cost = float(np.mean((error / model.output_scales()) ** 2))
    return -cost, {"terminal_quality": -cost}


def batch_quality_metrics(env, episode):
    trace = episode_trace(env, episode)
    metrics = trace["metrics"]
    error = np.asarray(trace["errors"][-1])
    physical_error = np.abs(error * trace["output_scale"])
    metrics.update(
        terminal_quality_cost=float(np.mean(error ** 2)),
        final_error=float(np.max(np.abs(error))),
        control_success=float(
            metrics["safe_completion"]
            and np.all(physical_error <= QUALITY_TOLERANCES)
        ),
    )
    metrics.update({
        f"endpoint_{row['name']}_error": float(value)
        for row, value in zip(env.unwrapped.model.output_schema(), physical_error)
    })
    return metrics


_BATCH_HORIZON = 100
_TRACKING_HORIZON = 50
_TARGET_ACTION_RANGE = (0.10, 0.90)
_TRACKING_TARGET_ACTION_RANGE = (0.80, 0.90)


def make_default_episode(model) -> EpisodeSpec:
    target_action = (0.85,)
    endpoint = model.batch_endpoint(
        target_action,
        horizon_steps=_TRACKING_HORIZON,
    )
    return EpisodeSpec(
        initial_state=tuple(model.initial_state()),
        initial_action=target_action,
        reference=tuple(endpoint["output"]),
        horizon=_TRACKING_HORIZON,
        terminal_at_horizon=True,
        disturbances=model.default_disturbances(),
    )


def _reachable_batch_target(
    model,
    rng,
    *,
    initial_state=None,
    horizon_steps=_BATCH_HORIZON,
    action_range=_TARGET_ACTION_RANGE,
):
    action = float(rng.uniform(*action_range))
    endpoint = model.batch_endpoint(
        [action],
        horizon_steps=horizon_steps,
        initial_state=initial_state,
    )
    return {
        "action": (action,),
        "reference": tuple(float(value) for value in endpoint["output"]),
    }


def _tracking_episode(model, rng) -> EpisodeSpec:
    target = _reachable_batch_target(
        model,
        rng,
        horizon_steps=_TRACKING_HORIZON,
        action_range=_TRACKING_TARGET_ACTION_RANGE,
    )
    return EpisodeSpec(
        initial_state=tuple(model.initial_state()),
        initial_action=target["action"],
        reference=target["reference"],
        horizon=_TRACKING_HORIZON,
        terminal_at_horizon=True,
        disturbances=model.default_disturbances(),
    )


def _disturbance_episode(model, rng) -> EpisodeSpec:
    start = int(rng.integers(20, 36))
    duration = int(rng.integers(30, 51))
    return EpisodeSpec(
        initial_state=tuple(model.initial_state()),
        initial_action=tuple(model.default_action()),
        reference=tuple(model.default_setpoint_vector()),
        horizon=_BATCH_HORIZON,
        terminal_at_horizon=True,
        disturbances=model.default_disturbances(),
        disturbance_schedule={
            start: {
                "growth_rate_factor": float(rng.uniform(0.80, 0.95)),
                "nucleation_rate_factor": float(rng.uniform(1.05, 1.20)),
                "solubility_concentration_bias": float(rng.uniform(2.0, 6.0)),
            },
            start + duration: model.default_disturbances(),
        },
    )


def _boundary_episode(model, rng) -> EpisodeSpec:
    initial_state = tuple(
        [*model.initial_state()[:4], float(rng.uniform(1.70, 1.95))]
    )
    action = (float(rng.uniform(0.10, 0.50)),)
    endpoint = model.batch_endpoint(
        action,
        horizon_steps=_BATCH_HORIZON,
        initial_state=initial_state,
    )
    return EpisodeSpec(
        initial_state=initial_state,
        initial_action=action,
        reference=tuple(endpoint["output"]),
        horizon=_BATCH_HORIZON,
        terminal_at_horizon=True,
        disturbances=model.default_disturbances(),
    )


def sample_training_episode(
    model, rng, reward_id, boundary: bool
) -> tuple[EpisodeSpec, str]:
    if reward_id != "batch-quality":
        raise ValueError(
            f"unsupported crystallization training reward {reward_id!r}"
        )
    boundary_concentration = float(rng.uniform(1.70, 1.95))
    if boundary:
        initial_state = tuple(
            [*model.initial_state()[:4], boundary_concentration]
        )
    else:
        initial_state = tuple(model.initial_state())
    target = _reachable_batch_target(
        model,
        rng,
        initial_state=initial_state,
        horizon_steps=_TRACKING_HORIZON,
        action_range=_TRACKING_TARGET_ACTION_RANGE,
    )
    return (
        EpisodeSpec(
            initial_state=initial_state,
            initial_action=target["action"],
            reference=target["reference"],
            horizon=_TRACKING_HORIZON,
            terminal_at_horizon=True,
            disturbances=model.default_disturbances(),
        ),
        "boundary-batch" if boundary else "interior",
    )


def sample_training_disturbance(model, rng):
    start = int(rng.integers(10, 18))
    duration = int(rng.integers(15, 26))
    return {
        start: {
            "growth_rate_factor": float(rng.uniform(0.80, 1.20)),
            "nucleation_rate_factor": float(rng.uniform(0.80, 1.20)),
            "solubility_concentration_bias": float(rng.uniform(-5.0, 5.0)),
        },
        start + duration: model.default_disturbances(),
    }


BENCHMARKS = {
    "tracking": Benchmark(
        id="tracking",
        description='Reach a sampled attainable crystal-quality target at the batch endpoint.',
        horizon=_TRACKING_HORIZON,
        reward_id="batch-quality",
        episode_factory=_tracking_episode,
        metric_function=batch_quality_metrics,
        ranking_metrics=(
            ("safe_completion", "maximize"),
            ("control_success", "maximize"),
            ("terminal_quality_cost", "minimize"),
        ),
    ),
    "disturbance-rejection": Benchmark(
        id="disturbance-rejection",
        description='Reach the batch-quality target under scheduled kinetic and solubility disturbances.',
        horizon=_BATCH_HORIZON,
        reward_id="batch-quality",
        episode_factory=_disturbance_episode,
        metric_function=batch_quality_metrics,
        ranking_metrics=(
            ("safe_completion", "maximize"),
            ("control_success", "maximize"),
            ("terminal_quality_cost", "minimize"),
        ),
    ),
    "boundary-safety": Benchmark(
        id="boundary-safety",
        description='Complete a high-concentration batch safely and reach its attainable endpoint target.',
        horizon=_BATCH_HORIZON,
        reward_id="batch-quality",
        episode_factory=_boundary_episode,
        metric_function=batch_quality_metrics,
        ranking_metrics=(
            ("safe_completion", "maximize"),
            ("control_success", "maximize"),
            ("terminal_quality_cost", "minimize"),
        ),
    ),
}
_PID = {
    "matrix_terms": [
        {
            "actuator": "cooling_temperature_fraction",
            "output": "coefficient_of_variation",
            "kp": 1.0,
            "ki": 0.001,
            "kd": 0.0,
        },
        {
            "actuator": "cooling_temperature_fraction",
            "output": "mean_crystal_size",
            "kp": -0.15,
            "ki": -0.0005,
            "kd": 0.0,
        },
    ],
}
_MPC = {
    "prediction_horizon": 10,
    "move_supp": [0.05],
    "cv_scale": [0.5, 3.5],
    "q_y": [1.0, 1.0],
}


SCENARIO = Scenario(
    id="crystallization",
    make_model=CrystallizationModel,
    control_dt=1.0,
    make_default_episode=make_default_episode,
    sample_training_episode=sample_training_episode,
    sample_training_disturbance=sample_training_disturbance,
    benchmarks=BENCHMARKS,
    rewards={
        "batch-quality": Reward(
            id="batch-quality",
            function=batch_quality_reward,
            episode_metric_function=batch_quality_metrics,
            primary_metric="return",
            metric_direction="maximize",
            safety_violation_penalty=100.0,
            success_criterion=SUCCESS_CRITERION,
        ),
    },
    default_reward="batch-quality",
    controller_config=ControllerPresets({"pid": _PID, "mpc": _MPC}, reward="batch-quality"),
)
__all__ = ["SCENARIO"]
