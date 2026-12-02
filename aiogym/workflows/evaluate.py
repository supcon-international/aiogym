"""Evaluate named policies on shared cases, with optional report export."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from aiogym.controllers.base import resolve_policy
from aiogym.core.io import jsonable
from aiogym.core.rollout import rollout

from ._metadata import environment_metadata, policy_metadata_for_environment

TRAINING_EVALUATION_SCHEMA_VERSION = "aiogym.training_evaluation.v5"
EVALUATION_SCHEMA_VERSION = "aiogym.evaluation.v7"
_POLICY_EVALUATION_SCHEMA_VERSION = "aiogym.evaluation.v6"


def evaluate(
    *,
    policies: Mapping[str, Any],
    env=None,
    seeds: Sequence[int] | None = None,
    protocol: Mapping[str, Any] | str | Path | None = None,
    reference_policy: str | None = None,
    max_steps: int | None = None,
    output: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate named policies on a single environment or a platform protocol.

    Use `env` and `seeds` for single-scene benchmarks. Alternatively supply
    `protocol` as a JSON manifest or a path to one. The protocol owns its
    environments, cases and splits. Optional export writes `protocol.json`
    with the manifest, summaries and scored cases. For multiple controllers,
    the report also includes one comparison row per controller and exports
    comparison.md and comparison.png. Gaps use the named reference_policy,
    defaulting to the first supplied controller. Online adaptation reports
    include adaptation_curve and export adaptation-curve.png, showing held-out
    tracking error against the number of interactions with the test device.

    In single-scene mode, values may be controller names, Policy objects, or
    observation-to-action callables. Each evaluation includes all trajectories.
    Omit output to return data without writing files. Otherwise, output must
    be a new or empty directory for comparison.json, trajectories.npz and
    comparison.svg. The caller retains ownership of env.
    """
    if not isinstance(policies, Mapping) or not policies:
        raise ValueError("policies must be a non-empty mapping")
    labels = tuple(policies)
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("policy labels must be non-empty strings")
    if protocol is not None:
        if env is not None or seeds is not None:
            raise ValueError("protocol supplies its own environments and seeds")
        from .protocols import _evaluate_protocol

        return _evaluate_protocol(protocol, policies, _max_steps(max_steps), output, reference_policy)
    if reference_policy is not None:
        raise ValueError("reference_policy requires a platform protocol")
    if env is None or seeds is None:
        raise TypeError("single-scene evaluation requires env and seeds")
    directory = None
    if output is not None:
        from ._evaluation_report import _prepare_output_directory, _write_evaluation_report

        directory = _prepare_output_directory(output)

    evaluations = {
        label: _evaluate(
            env=env,
            policy=policies[label],
            seeds=seeds,
            max_steps=max_steps,
            include_trajectories=True,
        )
        for label in labels
    }
    first = evaluations[labels[0]]
    ordered_seeds = first["seeds"]
    if any(result["seeds"] != ordered_seeds for result in evaluations.values()):
        raise ValueError("all policy evaluations must use identical ordered seeds")
    for evaluation in evaluations.values():
        for episode, reference in zip(evaluation["episodes"], first["episodes"]):
            if any(
                episode[field] != reference[field]
                for field in ("episode_spec", "episode_parameters", "runtime_variation")
            ):
                raise ValueError("paired comparisons require identical physical cases")
    ranking_metrics = first["ranking_metrics"]
    if any(
        result["ranking_metrics"] != ranking_metrics for result in evaluations.values()
    ):
        raise ValueError("all policy evaluations must use identical ranking metrics")
    first_schema = first["trajectory_schema"]
    static_schema_fields = (
        "time_unit",
        "state",
        "output",
        "action",
        "disturbance_names",
    )
    if any(
        any(
            result["trajectory_schema"][field] != first_schema[field]
            for field in static_schema_fields
        )
        for result in evaluations.values()
    ):
        raise ValueError("all policy evaluations must use compatible trajectory schemas")
    trajectory_schema = {
        **first_schema,
        "constraint_cost_names": sorted(
            {
                name
                for result in evaluations.values()
                for name in result["trajectory_schema"]["constraint_cost_names"]
            }
        ),
    }

    def ranking_key(label):
        result = evaluations[label]
        values = []
        for metric in ranking_metrics:
            value = result["aggregate"][metric["name"]][metric["aggregate"]]
            values.append(value if metric["direction"] == "minimize" else -value)
        return (*values, label)

    ordering = sorted(labels, key=ranking_key)
    trajectory_seed = ordered_seeds[0]
    result = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "success_criterion": first["success_criterion"],
        "environment": dict(first["environment"]),
        "trajectory_schema": trajectory_schema,
        "seeds": list(ordered_seeds),
        "trajectory_seed": trajectory_seed,
        "max_steps": first["max_steps"],
        "ranking_metrics": ranking_metrics,
        "ordering": ordering,
        "evaluations": evaluations,
    }
    if directory is not None:
        _write_evaluation_report(result, directory)
    return result


def _evaluate(*, env, policy, seeds, max_steps=None, include_trajectories):
    resolved_seeds = _validate_seeds(seeds)
    rollout_limit = _max_steps(max_steps)
    resolved_policy = resolve_policy(policy, env=env)
    base_env = env.unwrapped
    resolved_policy_metadata = policy_metadata_for_environment(resolved_policy, env)
    metric_function = (
        base_env.reward.episode_metric_function
        if base_env.benchmark is None
        else base_env.benchmark.metric_function
    )
    if metric_function is None:
        raise ValueError(
            f"Reward {base_env.reward.id!r} does not define episode_metric_function"
        )
    ranking_metrics = (
        ((base_env.reward.primary_metric, base_env.reward.metric_direction),)
        if base_env.benchmark is None
        else base_env.benchmark.ranking_metrics
    )
    if ranking_metrics[0][0] is None:
        raise ValueError("Reward must define a primary metric for evaluation")

    episodes = []
    metric_names = None
    for seed in resolved_seeds:
        episode = rollout(
            env,
            resolved_policy,
            seed=seed,
            max_steps=rollout_limit,
            policy_metadata=resolved_policy_metadata,
        )
        metrics = _episode_metrics(metric_function, env, episode)
        names = tuple(metrics)
        if metric_names is None:
            metric_names = names
        elif names != metric_names:
            raise ValueError(
                "episode_metric_function returned inconsistent metric names"
            )
        transitions = episode.transitions
        episodes.append(
            {
                "seed": seed,
                "return": episode.episode_return,
                "length": len(transitions),
                "terminated": bool(transitions and transitions[-1].terminated),
                "truncated": bool(transitions and transitions[-1].truncated),
                "episode_spec": jsonable(episode.reset_info["episode_spec"]),
                "episode_family": episode.reset_info["episode_family"],
                "episode_parameters": jsonable(
                    episode.reset_info["episode_parameters"]
                ),
                "runtime_variation": jsonable(episode.reset_info["runtime_variation"]),
                "metrics": metrics,
                **({"trajectory": _trajectory(episode)} if include_trajectories else {}),
            }
        )

    aggregate = {
        "episode_return": _summary([row["return"] for row in episodes]),
        "episode_length": _summary([row["length"] for row in episodes]),
    }
    aggregate.update(
        {
            metric: _summary([row["metrics"][metric] for row in episodes])
            for metric in metric_names
        }
    )
    missing_ranking_metrics = [
        name for name, _direction in ranking_metrics if name not in metric_names
    ]
    if missing_ranking_metrics:
        raise ValueError(
            f"ranking metrics are missing from episode metrics: {missing_ranking_metrics}"
        )
    result = {
        "schema_version": _POLICY_EVALUATION_SCHEMA_VERSION,
        "environment": environment_metadata(env),
        "policy": resolved_policy_metadata,
        "seeds": list(resolved_seeds),
        "max_steps": rollout_limit,
        "ranking_metrics": [
            {
                "name": name,
                "direction": direction,
                "aggregate": (
                    "mean"
                    if name in {"unsafe_rate", "safe_completion", "control_success", "settling_rate", "return"}
                    else "median"
                ),
            }
            for name, direction in ranking_metrics
        ],
        "episodes": episodes,
        "success_criterion": base_env.reward.success_criterion,
        "return_distribution": [row["return"] for row in episodes],
        "aggregate": aggregate,
    }
    if include_trajectories:
        result["trajectory_schema"] = _trajectory_schema(base_env, episodes)
    return result


def _validation_rows(history, curve):
    if history.get("schema_version") != TRAINING_EVALUATION_SCHEMA_VERSION:
        raise ValueError("unsupported validation history schema")
    if (
        not isinstance(history.get("success_criterion"), str)
        or not history["success_criterion"].strip()
    ):
        raise ValueError("validation history requires success_criterion")
    seeds = history.get("seeds")
    records = history.get("records")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
            for seed in seeds
        )
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("validation seeds must be distinct non-negative integers")
    if not isinstance(records, list) or not records:
        raise ValueError("validation records must be a non-empty list")
    previous_step = int(curve["initial_steps"]) - 1
    cases = None
    rows = []
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("validation record must be a mapping")
        step = _integer_field(record, "step", minimum=0)
        if not previous_step < step <= curve["actual_steps"]:
            raise ValueError(
                "validation steps must increase within the training interval"
            )
        previous_step = step
        episodes = record.get("episodes")
        if (
            not isinstance(episodes, list)
            or not all(isinstance(episode, Mapping) for episode in episodes)
            or [episode.get("seed") for episode in episodes] != seeds
        ):
            raise ValueError(
                "each validation record must contain the same ordered seeds"
            )
        current_cases = []
        for episode in episodes:
            spec = episode.get("episode_spec")
            metrics = episode.get("metrics")
            if not isinstance(spec, Mapping) or not isinstance(metrics, Mapping):
                raise ValueError("validation episodes require episode_spec and metrics")
            current_cases.append((spec, episode.get("runtime_variation", {})))
            _finite_field(episode, "return")
        if cases is None:
            cases = current_cases
        elif cases != current_cases:
            raise ValueError("validation cases must remain fixed across records")
        summary = _validation_summary(episodes)
        rows.append(
            {
                "step": step,
                **summary,
                "safe_completion": summary["safe_completion"] * 100,
                "control_success": summary["control_success"] * 100,
            }
        )
    if (
        rows[0]["step"] != curve["initial_steps"]
        or rows[-1]["step"] != curve["actual_steps"]
    ):
        raise ValueError("validation must cover the initial and final training steps")
    best_step = _integer_field(history, "best_step", minimum=0)
    if best_step not in [row["step"] for row in rows]:
        raise ValueError("best_step must identify a validation record")
    return rows


def _integer_field(row: Mapping[str, Any], name: str, *, minimum: int) -> int:
    if name not in row:
        raise ValueError(f"training curve row is missing {name!r}")
    value = row[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"training curve {name} must be an integer")
    if value < minimum:
        raise ValueError(f"training curve {name} must be at least {minimum}")
    return value


def _finite_field(row: Mapping[str, Any], name: str) -> float:
    if name not in row:
        raise ValueError(f"training curve row is missing {name!r}")
    value = float(row[name])
    if not math.isfinite(value):
        raise ValueError(f"training curve {name} must be finite")
    return value


def _validation_summary(episodes):
    """Summarize validated cases for checkpoint selection and its learning curve."""
    returns, safe, successful = [], [], []
    for episode in episodes:
        metrics = episode["metrics"]
        for name in ("safe_completion", "control_success"):
            if name not in metrics:
                raise ValueError(f"validation episodes require metric {name!r}")
            value = metrics[name]
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"validation metric {name!r} must be a finite number")
        if (metrics["safe_completion"] not in (0, 1)
            or metrics["control_success"] not in (0, 1)
            or metrics["control_success"] > metrics["safe_completion"]):
            raise ValueError("validation success metrics must be binary and success requires safety")
        safe.append(metrics["safe_completion"])
        successful.append(metrics["control_success"])
        returns.append(episode["return"])
    return {
        "mean_return": float(np.mean(returns)),
        "median_return": float(np.median(returns)),
        "p10_return": float(np.quantile(returns, 0.1)),
        "safe_completion": float(np.mean(safe)),
        "control_success": float(np.mean(successful)),
    }


def _episode_metrics(metric_function, env, episode) -> dict[str, float]:
    raw = metric_function(env, episode)
    if not isinstance(raw, Mapping):
        raise TypeError("episode_metric_function must return a mapping")
    metrics = {}
    for name in sorted(raw):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("episode metric names must be non-empty strings")
        value = raw[name]
        if isinstance(value, bool):
            raise TypeError(f"episode metric {name!r} must be numeric")
        resolved = float(value)
        if not math.isfinite(resolved):
            raise ValueError(f"episode metric {name!r} must be finite")
        metrics[name] = resolved
    return metrics


def _summary(values) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("metric values must be a non-empty finite sequence")
    median = float(np.median(array))
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "median": median,
        "mad": float(np.median(np.abs(array - median))),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def _trajectory(episode) -> dict[str, Any]:
    transitions = episode.transitions
    return {
        "physical_time": [float(row.physical_time) for row in transitions],
        "true_state": [
            _finite_vector("true_state", row.info["true_state"]) for row in transitions
        ],
        "output": [_finite_vector("output", row.info["y"]) for row in transitions],
        "reference": [
            _finite_vector("reference", row.info["transition_reference"])
            for row in transitions
        ],
        "commanded_action": [
            _finite_vector("commanded_action", row.info["commanded_action"])
            for row in transitions
        ],
        "channel_action": [
            _finite_vector("channel_action", row.info["channel_action"])
            for row in transitions
        ],
        "applied_action": [
            _finite_vector("applied_action", row.info["applied_action"])
            for row in transitions
        ],
        "reward": [float(row.reward) for row in transitions],
        "disturbance": [
            _finite_mapping("disturbance", row.info["transition_disturbance"])
            for row in transitions
        ],
        "constraint_costs": [
            _finite_mapping("constraint_costs", row.info["constraint_costs"])
            for row in transitions
        ],
        "minimum_safety_margin": [
            float(row.info["minimum_safety_margin"]) for row in transitions
        ],
    }


def _trajectory_schema(base_env, episodes) -> dict[str, Any]:
    model = base_env.model
    disturbance_names = sorted(
        {
            name
            for episode in episodes
            for row in episode["trajectory"]["disturbance"]
            for name in row
        }
    )
    constraint_names = sorted(
        {
            name
            for episode in episodes
            for row in episode["trajectory"]["constraint_costs"]
            for name in row
        }
    )
    return {
        "time_unit": _time_unit(model),
        "state": _named_schema(model.state_schema()),
        "output": _named_schema(model.output_schema()),
        "action": _named_schema(model.action_schema()),
        "disturbance_names": disturbance_names,
        "constraint_cost_names": constraint_names,
    }


def _time_unit(model) -> str:
    unit = getattr(model, "time_unit", "s")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("model time_unit must be a non-empty string")
    return unit


def _named_schema(rows) -> list[dict[str, Any]]:
    schema = []
    for row in rows:
        if "name" not in row:
            raise ValueError("trajectory schema rows must contain a name")
        resolved = {"name": str(row["name"])}
        if "unit" in row:
            resolved["unit"] = str(row["unit"])
        if "low" in row and "high" in row:
            low = float(row["low"])
            high = float(row["high"])
            if math.isfinite(low) and math.isfinite(high):
                resolved["low"] = low
                resolved["high"] = high
        schema.append(resolved)
    return schema


def _finite_vector(name, values) -> list[float]:
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"trajectory {name} must contain finite values")
    return array.tolist()


def _finite_mapping(name, values) -> dict[str, float]:
    if not isinstance(values, Mapping):
        raise TypeError(f"trajectory {name} must be a mapping")
    resolved = {str(key): float(value) for key, value in values.items()}
    if not all(math.isfinite(value) for value in resolved.values()):
        raise ValueError(f"trajectory {name} must contain finite values")
    return resolved


def _validate_seeds(values: Sequence[int]) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("seeds must be a sequence of non-negative integers")
    seeds = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("seeds must be a sequence of non-negative integers")
        seed = int(value)
        if seed < 0:
            raise ValueError("seeds must be non-negative integers")
        seeds.append(seed)
    if not seeds:
        raise ValueError("seeds must not be empty")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must not contain duplicates")
    return tuple(seeds)


def _max_steps(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("max_steps must be a positive integer")
    resolved = int(value)
    if resolved <= 0:
        raise ValueError("max_steps must be a positive integer")
    return resolved


__all__ = ["EVALUATION_SCHEMA_VERSION", "evaluate"]
