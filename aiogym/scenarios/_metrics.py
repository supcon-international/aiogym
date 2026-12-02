"""Reward-owned episode metric implementations for built-in scenarios."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

DEFAULT_SETTLING_FRACTION = 0.1
REGULATION_SUCCESS_CRITERION = (
    "Safe full episode; last 10% of planned control steps continuously within "
    "scenario settling tolerances."
)


def regulation_control_success(*, safe_completion, settling_time, horizon, control_dt,
                               settling_fraction=DEFAULT_SETTLING_FRACTION):
    """Apply the regulation success criterion."""
    return float(safe_completion and settling_time
                 <= (horizon - math.ceil(horizon * settling_fraction)) * control_dt)


def regulation_episode_metrics(
    env,
    episode,
    *,
    output_scale=None,
    settling_tolerance=None,
) -> dict[str, float]:
    trace = episode_trace(
        env,
        episode,
        output_scale=output_scale,
    )
    metrics = dict(trace["metrics"])
    matrix = np.asarray(trace["errors"], dtype=float)
    if matrix.size:
        absolute = np.abs(matrix)
        tolerance = _normalized_settling_tolerance(
            settling_tolerance,
            trace["output_scale"],
        )
        metrics.update(
            {
                "tracking_iae": float(np.sum(absolute) * trace["dt"]),
                "tracking_ise": float(np.sum(matrix**2) * trace["dt"]),
                "tracking_itae": float(
                    sum(
                        (index + 1) * trace["dt"] * float(np.sum(row)) * trace["dt"]
                        for index, row in enumerate(absolute)
                    )
                ),
                "overshoot": float(np.max(np.maximum(matrix, 0.0))),
                "final_error": float(np.max(absolute[-1])),
                "settling_time": _settling_time(
                    absolute,
                    trace["dt"],
                    tolerance=tolerance,
                ),
            }
        )
        metrics["control_success"] = regulation_control_success(
            safe_completion=metrics["safe_completion"],
            settling_time=metrics["settling_time"],
            horizon=episode.reset_info["episode_spec"]["horizon"],
            control_dt=trace["dt"],
        )
        event_steps = sorted(
            int(step)
            for step in episode.reset_info["episode_spec"]["disturbance_schedule"]
        )
        if event_steps:
            first = min(event_steps)
            last = max(event_steps)
            metrics["disturbance_iae"] = float(np.sum(absolute[first:]) * trace["dt"])
            metrics["disturbance_ise"] = float(
                np.sum(matrix[first:] ** 2) * trace["dt"]
            )
            metrics["recovery_time"] = _recovery_time(
                absolute,
                trace["dt"],
                start_step=last,
                tolerance=tolerance,
            )
    return metrics


def episode_trace(env, episode, *, output_scale=None) -> dict[str, Any]:
    transitions = episode.transitions
    if not transitions:
        raise ValueError("episode metrics require at least one transition")
    first_output, _ = _output_reference(transitions[0])
    dt = float(env.unwrapped.control_dt)
    hours_per_unit = {"s": 1 / 3600, "h": 1}[getattr(env.unwrapped.model, "time_unit", "s")]
    previous_time = 0.0
    metrics = {
        "return": float(episode.episode_return),
        "constraint_violations": 0.0,
        "termination": float(bool(transitions and transitions[-1].terminated)),
        "energy": 0.0,
        "constraint_violation_cost": 0.0,
    }
    errors = []
    scale = _output_scale(env, len(first_output), output_scale=output_scale)
    minimum_safety_margin = math.inf
    first_violation_step = None
    for transition in transitions:
        info = transition.info
        constraints = info["constraint_costs"]
        violated = any(float(value) > 0.0 for value in constraints.values())
        metrics["constraint_violations"] += float(violated)
        metrics["constraint_violation_cost"] += sum(
            max(0.0, float(value)) for value in constraints.values()
        )
        minimum_safety_margin = min(
            minimum_safety_margin, float(info["minimum_safety_margin"])
        )
        if violated and first_violation_step is None:
            first_violation_step = transition.step_index + 1
        metrics["energy"] += float(info["energy_kw"]) * (transition.physical_time - previous_time) * hours_per_unit
        previous_time = transition.physical_time
        output, reference = _output_reference(transition)
        errors.append((output - reference) / scale)
    step_count = len(transitions)
    metrics.update(
        {
            "unsafe_rate": float(metrics["constraint_violations"] / step_count),
            "safe_completion": float(
                (transitions[-1].terminated and not transitions[-1].truncated
                 if episode.reset_info["episode_spec"].get("terminal_at_horizon", False)
                 else transitions[-1].truncated and not transitions[-1].terminated)
                and step_count == episode.reset_info["episode_spec"]["horizon"]
                and metrics["constraint_violations"] == 0
            ),
            "minimum_safety_margin": float(minimum_safety_margin),
            "time_to_violation": float(
                transitions[-1 if first_violation_step is None else first_violation_step - 1].physical_time
            ),
        }
    )
    return {
        "dt": dt,
        "metrics": metrics,
        "errors": errors,
        "output_scale": scale,
    }


def _output_reference(transition):
    info = transition.info
    reference = info["transition_reference"]
    output = info["y"]
    output = np.asarray(output, dtype=float).reshape(-1)
    reference = np.asarray(reference, dtype=float).reshape(-1)
    if output.shape != reference.shape:
        raise ValueError("output and transition reference shapes must match")
    return output, reference


def _output_scale(env, size, *, output_scale=None):
    source = (
        env.unwrapped.model.output_scales() if output_scale is None else output_scale
    )
    values = np.asarray(source, dtype=float).reshape(-1)
    if values.shape != (size,) or not np.all(values > 0):
        raise ValueError("controlled output scales must be positive and match outputs")
    return values


def _normalized_settling_tolerance(settling_tolerance, output_scale):
    if settling_tolerance is None:
        return 0.02
    scale = np.asarray(output_scale, dtype=float).reshape(-1)
    tolerance = np.asarray(settling_tolerance, dtype=float).reshape(-1)
    if tolerance.shape != scale.shape:
        raise ValueError(
            "settling_tolerance must match the controlled outputs"
        )
    if not np.all(np.isfinite(tolerance)) or np.any(tolerance <= 0.0):
        raise ValueError("settling_tolerance values must be finite and positive")
    return tolerance / scale


def _settling_time(absolute_errors, dt, tolerance=0.02):
    unsettled = np.any(absolute_errors > tolerance, axis=1)
    indexes = np.flatnonzero(unsettled)
    return 0.0 if indexes.size == 0 else float((indexes[-1] + 1) * dt)


def _recovery_time(absolute_errors, dt, *, start_step, tolerance=0.02):
    remaining = np.asarray(absolute_errors[start_step:], dtype=float)
    if remaining.size == 0:
        return 0.0
    unsettled = np.any(remaining > tolerance, axis=1)
    indexes = np.flatnonzero(unsettled)
    return 0.0 if indexes.size == 0 else float((indexes[-1] + 1) * dt)


__all__ = ["regulation_episode_metrics"]


def regulation_reward(state, action, next_state, context):
    del state, action
    model = context["model"]
    output = np.asarray(model.outputs(next_state), dtype=float)
    reference = np.asarray(context["reference"], dtype=float)
    scale = np.asarray(model.output_scales(), dtype=float)
    rate = float(np.mean(((output - reference) / scale) ** 2))
    cost = float(context["control_dt"]) * rate
    return -cost, {"tracking_error": -cost, "slew": 0.0, "effort": 0.0}
