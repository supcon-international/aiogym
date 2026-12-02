"""Score frozen snapshots on independently reset copies of a test device."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from statistics import fmean

import numpy as np

from aiogym._catalog import get_scenario
from aiogym.controllers.policies import FunctionPolicy
from aiogym.core.contracts import validate_policy
from aiogym.core.env import make_env
from aiogym.core.io import jsonable
from aiogym.core.rollout import rollout

from .evaluate import _max_steps, _validate_seeds, evaluate
from .protocols import _copy_policy


def _case_env(scenario, device, benchmark, spec):
    """Keep native benchmark metrics and policy reset semantics on a device clone."""
    case = replace(benchmark, episode_factory=lambda model, rng: spec)
    definition = replace(scenario, make_model=lambda _: scenario.make_model(device["parameters"]),
                         benchmarks={case.id: case})
    return make_env(definition, benchmark=case.id)


def _test_devices(scenario, splits):
    if not isinstance(splits, Mapping) or set(splits) != {"train", "development", "test"}:
        raise ValueError("devices must declare train, development and test splits")
    seen_ids, parameters = set(), []
    for role, devices in splits.items():
        if not isinstance(devices, list) or (role == "test" and not devices):
            raise ValueError(f"devices.{role} must be a list (test cannot be empty)")
        for device in devices:
            if not isinstance(device, Mapping) or set(device) != {"id", "parameters"}:
                raise ValueError("each device requires exactly id and parameters")
            name = device["id"]
            if not isinstance(name, str) or not name.strip() or name in seen_ids:
                raise ValueError(f"duplicate or invalid device id: {name!r}")
            if not isinstance(device["parameters"], Mapping):
                raise TypeError("device parameters must be a mapping")
            resolved = jsonable(scenario.make_model(device["parameters"]).resolved_parameters)
            if resolved in parameters:
                raise ValueError("device parameters repeat the same physical device")
            seen_ids.add(name)
            parameters.append(resolved)
    return splits["test"]


def _case_plans(scenario, model, protocol):
    physical_cases, plans = [], {}
    for role in ("adaptation", "test"):
        groups = protocol[role]
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"{role} must contain at least one case group")
        plan = []
        for group in groups:
            if not isinstance(group, Mapping) or set(group) != {"benchmark", "seeds"}:
                raise ValueError(f"{role} groups require exactly benchmark and seeds")
            benchmark = scenario.benchmarks[group["benchmark"]]
            for seed in _validate_seeds(group["seeds"]):
                spec = benchmark.make_episode(model, seed)
                if spec in physical_cases:
                    raise ValueError("duplicate physical episode in adaptation/test cases")
                physical_cases.append(spec)
                plan.append((benchmark, seed, spec))
        plans[role] = plan
    return plans


def _interlocked(constraints):
    return any(value > 0 for value in constraints.values())


def _adapt(scenario, device, plan, original, label, budget, checkpoints):
    learner = _copy_policy(original)
    validate_policy(learner)
    if not callable(getattr(learner, "observe", None)):
        raise TypeError(f"online policy {label!r} must provide observe()")
    acting = FunctionPolicy(
        getattr(learner, "act_adapting", learner.act), reset=learner.reset,
        metadata=learner.metadata(),
    )
    snapshots = {0: _copy_policy(learner)}
    steps = 0
    locked = False
    windows = []

    def learn(row):
        nonlocal steps, locked
        learner.observe(
            observation=row.observation.copy(), action=row.action.copy(), reward=row.reward,
            next_observation=row.next_observation.copy(),
            terminated=row.terminated, truncated=row.truncated,
        )
        steps += 1
        locked = _interlocked(row.info["constraint_costs"])
        if steps in checkpoints and not locked:
            snapshots[steps] = _copy_policy(learner)

    for benchmark, seed, spec in plan:
        with closing(_case_env(scenario, device, benchmark, spec)) as env:
            episode = rollout(
                env, acting, seed=seed,
                max_steps=min(budget - steps, spec.horizon), on_transition=learn,
            )
        last = episode.transitions[-1]
        windows.append({
            "benchmark": benchmark.id, "seed": seed, "steps": len(episode.transitions),
            "return": episode.episode_return, "interlock": locked,
            "budget_truncated": not (last.terminated or last.truncated),
            "episode_spec": spec.as_dict(),
        })
        if locked or steps == budget:
            break
    return snapshots, {
        "device": device["id"], "policy": label, "steps": steps, "interlock": locked,
        "missing_checkpoints": [step for step in checkpoints if step not in snapshots],
        "windows": windows,
    }


def _score(scenario, device, case, snapshot, label, checkpoint, max_steps):
    benchmark, seed, spec = case
    with closing(_case_env(scenario, device, benchmark, spec)) as env:
        evaluation = evaluate(
            env=env, policies={label: _copy_policy(snapshot)},
            seeds=[seed], max_steps=max_steps,
        )
    episode = evaluation["evaluations"][label]["episodes"][0]
    trajectory = episode["trajectory"]
    interlock = any(_interlocked(costs) for costs in trajectory["constraint_costs"])
    complete = (
        episode["length"] == spec.horizon
        and (episode["terminated"] or episode["truncated"])
        and not interlock
    )
    output_schema = evaluation["trajectory_schema"]["output"]
    error = np.abs(np.asarray(trajectory["output"]) - trajectory["reference"]).mean(axis=0)
    output_mae = {channel["name"]: float(value) if complete else None
                  for channel, value in zip(output_schema, error, strict=True)}
    mean_mm = 1000 * float(error.mean()) if complete and all(
        channel.get("unit") == "m" for channel in output_schema
    ) else None
    return {
        "device": device["id"], "policy": label, "checkpoint": checkpoint,
        "benchmark": benchmark.id, "seed": seed, "complete": complete, "interlock": interlock,
        "output_mae": output_mae, "mean_mae_mm": mean_mm, "evaluation": evaluation,
    }


def _gain(before, after):
    return None if before is None or after is None else before - after


def _full_mean(values):
    values = list(values)
    return fmean(values) if values and None not in values else None


def _score_device(scenario, device, test, snapshots, label, max_steps):
    cases, summary, baseline = [], [], {}
    for step, snapshot in snapshots.items():
        rows = []
        for case in test:
            row = _score(scenario, device, case, snapshot, label, step, max_steps)
            key = (row["benchmark"], row["seed"])
            if step == 0:
                baseline[key] = row
            frozen = baseline[key]
            row["improvement_mm"] = _gain(frozen["mean_mae_mm"], row["mean_mae_mm"])
            row["improvement_by_output"] = {
                name: _gain(frozen["output_mae"][name], value)
                for name, value in row["output_mae"].items()
            }
            rows.append(row)
        cases.extend(rows)
        summary.append({
            "device": device["id"], "policy": label, "checkpoint": step, "cases": len(rows),
            "safe_completions": sum(row["complete"] for row in rows),
            "interlocks": sum(row["interlock"] for row in rows),
            "mean_mae_mm": _full_mean(row["mean_mae_mm"] for row in rows),
            "improvement_mm": _full_mean(row["improvement_mm"] for row in rows),
            "output_mae": {
                name: _full_mean(row["output_mae"][name] for row in rows)
                for name in rows[0]["output_mae"]
            },
            "improvement_by_output": {
                name: _full_mean(row["improvement_by_output"][name] for row in rows)
                for name in rows[0]["output_mae"]
            },
        })
    return cases, summary


def run_online_protocol(protocol, policies, max_steps):
    scenario = get_scenario(protocol["scenario"])
    if scenario.make_environment is not None:
        raise ValueError("online adaptation requires a parameterized direct-control simulator")
    devices = _test_devices(scenario, protocol["devices"])
    budget = _max_steps(protocol["budget_steps"])
    checkpoints = _validate_seeds(protocol["checkpoints"])
    if (
        budget is None or checkpoints != tuple(sorted(checkpoints))
        or checkpoints[0] != 0 or checkpoints[-1] != budget
    ):
        raise ValueError("checkpoints must increase from zero through budget_steps")
    adaptations, cases, summary = [], [], []
    for device in devices:
        model = scenario.make_model(device["parameters"])
        plans = _case_plans(scenario, model, protocol)
        if sum(spec.horizon for _, _, spec in plans["adaptation"]) < budget:
            raise ValueError("adaptation cases do not cover the interaction budget")
        for label, policy in policies.items():
            snapshots, deployment = _adapt(
                scenario, device, plans["adaptation"], policy, label, budget, checkpoints,
            )
            adaptations.append(deployment)
            scores, device_summary = _score_device(
                scenario, device, plans["test"], snapshots, label, max_steps,
            )
            cases.extend(scores)
            summary.extend(device_summary)

    across_devices = []
    output_names = tuple(summary[0]["output_mae"])
    for label in policies:
        for step in checkpoints:
            rows = [row for row in summary if row["policy"] == label and row["checkpoint"] == step]
            all_reached = len(rows) == len(devices)
            across_devices.append({
                "policy": label, "checkpoint": step, "devices_reached": len(rows),
                "test_devices": len(devices), "score_interlocks": sum(row["interlocks"] for row in rows),
                "mean_mae_mm": _full_mean(row["mean_mae_mm"] for row in rows) if all_reached else None,
                "improvement_mm": _full_mean(row["improvement_mm"] for row in rows) if all_reached else None,
                "output_mae": {
                    name: _full_mean(row["output_mae"][name] for row in rows) if all_reached else None
                    for name in output_names
                },
                "improvement_by_output": {
                    name: _full_mean(row["improvement_by_output"][name] for row in rows) if all_reached else None
                    for name in output_names
                },
            })
    return {"cases": cases, "summary": summary, "adaptation": adaptations, "across_devices": across_devices}
