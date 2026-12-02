"""Test split isolation and equal-scene reporting at the public entry point."""

from dataclasses import replace

import pytest

from aiogym import evaluate
from aiogym.scenarios import BUILTIN_SCENARIOS
from aiogym.workflows._scene_protocols import _summary


def group(scenario, *seeds):
    return {"scenario": scenario, "benchmark": "tracking", "seeds": list(seeds)}


def shared():
    return {
        "kind": "shared_control",
        "train": [group("heater", 1), group("hvac", 1)],
        "development": [group("heater", 2)],
        "test": [group("heater", 3, 4), group("hvac", 3)],
    }


class CountingPolicy:
    def __init__(self):
        self.steps = 0

    def reset(self, seed=None):
        self.steps = 0

    def act(self, observation, context):
        self.steps += 1
        return [0.5, 0.5]

    def metadata(self):
        return {"id": "counting"}


def test_shared_control_scores_only_test_groups_and_preserves_policy():
    policy = CountingPolicy()
    report = evaluate(protocol=shared(), policies={"one": policy}, max_steps=1)
    assert [(case["scenario"], case["seeds"]) for case in report["cases"]] == [
        ("heater", [3, 4]), ("hvac", [3]),
    ]
    assert policy.steps == 0
    summary = report["summary"]["one"]
    assert summary["by_scenario"]["heater"]["episodes"] == 2
    assert summary["by_scenario"]["heater"]["budget_truncated"] == 2
    assert summary["safe_completion"] is None and summary["control_success"] is None


def test_generalization_rejects_overlap_even_with_different_seeds():
    config = {
        "kind": "cross_scene_generalization",
        "train": [group("heater", 1)],
        "development": [group("hvac", 1)],
        "test": [group("heater", 2)],
    }
    policy = CountingPolicy()
    with pytest.raises(ValueError, match="disjoint"):
        evaluate(protocol=config, policies={"one": policy}, max_steps=1)
    config["test"] = [group("cstr", 1)]
    report = evaluate(protocol=config, policies={"one": policy}, max_steps=1)
    assert [case["scenario"] for case in report["cases"]] == ["cstr"]


@pytest.mark.parametrize(("role", "cases", "error"), [
    ("development", [group("heater", 3)], "duplicate case"),
    ("test", [group("heater", 3)], "at least two"),
    ("test", [group("hvac", 3), group("cstr", 3)], "occur in train"),
])
def test_shared_control_checks_splits_before_evaluation(role, cases, error):
    config = shared()
    config[role] = cases
    with pytest.raises(ValueError, match=error):
        evaluate(protocol=config, policies={"one": CountingPolicy()}, max_steps=1)


def test_shared_control_rejects_identical_physical_cases_under_different_seeds(monkeypatch):
    heater = BUILTIN_SCENARIOS["heater"]
    tracking = heater.benchmarks["tracking"]
    fixed_case = tracking.make_episode(heater.make_model(None), 1)
    fixed_tracking = replace(tracking, episode_factory=lambda model, rng: fixed_case)
    monkeypatch.setitem(BUILTIN_SCENARIOS, "heater", replace(
        heater, benchmarks={**heater.benchmarks, "tracking": fixed_tracking},
    ))
    with pytest.raises(ValueError, match="physical case across train and development"):
        evaluate(protocol=shared(), policies={"one": CountingPolicy()}, max_steps=1)


def test_macro_rates_weight_scenes_equally_and_preserve_missing_metrics():
    def scored(scenario, episodes):
        rows = [{"metrics": metrics, "truncated": False, "terminated": True}
                for metrics in episodes]
        return {"scenario": scenario, "evaluation": {"evaluations": {"one": {"episodes": rows}}}}

    cases = [scored("heater", [{"safe_completion": 1, "control_success": 1}] * 3),
             scored("hvac", [{"safe_completion": 0}])]
    summary = _summary(cases, ["one"])["one"]
    assert summary["safe_completion"] == 0.5
    assert summary["control_success"] is None
    assert summary["by_scenario"]["hvac"]["control_success"] is None
