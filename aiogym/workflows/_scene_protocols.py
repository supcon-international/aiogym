"""Evaluate one frozen controller across declared, reproducible scenario splits."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import closing
from hashlib import sha256
from statistics import fmean

from aiogym._catalog import get_scenario
from aiogym.core.io import canonical_json_bytes

from .evaluate import _validate_seeds, evaluate


_RATES = ("safe_completion", "control_success")


def _test_groups(protocol):
    scenes = {}
    case_roles = {}
    for role in ("train", "development", "test"):
        groups = protocol.get(role)
        if not isinstance(groups, Sequence) or isinstance(groups, str) or not groups:
            raise ValueError(f"{role} must be a non-empty sequence of case groups")
        scenes[role] = set()
        for group in groups:
            if not isinstance(group, Mapping) or set(group) != {"scenario", "benchmark", "seeds"}:
                raise ValueError(f"{role} groups require exactly scenario, benchmark and seeds")
            scenario, benchmark = group["scenario"], group["benchmark"]
            if not isinstance(scenario, str) or not isinstance(benchmark, str):
                raise TypeError("scenario and benchmark must be names")
            if benchmark not in get_scenario(scenario).benchmarks:
                raise ValueError(f"unknown benchmark {benchmark!r} for {scenario!r}")
            scenes[role].add(scenario)
            for seed in _validate_seeds(group["seeds"]):
                key = (scenario, benchmark, seed)
                if key in case_roles:
                    raise ValueError(f"duplicate case {key!r} in {case_roles[key]} and {role}")
                case_roles[key] = role

    train, development, test = (scenes[role] for role in ("train", "development", "test"))
    if protocol["kind"] == "shared_control":
        if len(test) < 2:
            raise ValueError("shared control must score at least two scenarios")
        if (development | test) - train:
            raise ValueError("shared control development and test scenarios must occur in train")
        _check_physical_splits(case_roles, development | test)
    elif train & development or train & test or development & test:
        raise ValueError("cross-scene generalization requires disjoint train, development and test scenarios")
    return protocol["test"]


def _check_physical_splits(case_roles, scored_scenarios):
    """A new seed on a fixed or finite case factory can reproduce a seen case."""
    models = {}
    seen = {}
    for (scenario, benchmark, seed), role in case_roles.items():
        if scenario not in scored_scenarios:
            continue
        definition = get_scenario(scenario)
        if scenario not in models:
            models[scenario] = definition.make_model(None)
        episode = definition.benchmarks[benchmark].make_episode(models[scenario], seed)
        key = (scenario, sha256(canonical_json_bytes(episode.as_dict())).digest())
        previous = seen.setdefault(key, role)
        if previous != role:
            raise ValueError(
                f"{scenario}/{benchmark} seed {seed} repeats a physical case across {previous} and {role}"
            )


def _scene_rates(episodes):
    budget_truncated = sum(not (ep["terminated"] or ep["truncated"]) for ep in episodes)
    rates = {}
    for metric in _RATES:
        values = [episode["metrics"].get(metric) for episode in episodes]
        rates[metric] = None if budget_truncated or None in values else fmean(values)
    return {"episodes": len(episodes), "budget_truncated": budget_truncated, **rates}


def _summary(cases, labels):
    summary = {}
    for label in labels:
        episodes_by_scene = defaultdict(list)
        for case in cases:
            evaluation = case["evaluation"]["evaluations"][label]
            episodes_by_scene[case["scenario"]].extend(evaluation["episodes"])
        by_scenario = {name: _scene_rates(episodes) for name, episodes in episodes_by_scene.items()}
        averages = {}
        for metric in _RATES:
            values = [scene[metric] for scene in by_scenario.values()]
            averages[metric] = None if None in values else fmean(values)
        summary[label] = {"by_scenario": by_scenario, **averages}
    return summary


def run_scene_protocol(protocol, policies, max_steps):
    """Score only test cases. Training and development describe prior exposure."""
    from aiogym import make_env
    from .protocols import _copy_policy

    cases = []
    for group in _test_groups(protocol):
        frozen = {label: _copy_policy(policy) for label, policy in policies.items()}
        with closing(make_env(group["scenario"], benchmark=group["benchmark"])) as env:
            evaluation = evaluate(env=env, policies=frozen, seeds=group["seeds"], max_steps=max_steps)
        cases.append({**group, "seeds": evaluation["seeds"], "evaluation": evaluation})
    return {"cases": cases, "summary": _summary(cases, policies)}
