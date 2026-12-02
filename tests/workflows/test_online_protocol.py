import json
from dataclasses import replace

import numpy as np
import pytest

from aiogym import evaluate
from aiogym.scenarios.three_tank import SCENARIO
from aiogym.scenarios.three_tank.model import ThreeTankModel
from aiogym.workflows import _online_protocol


class Learner:
    def __init__(self, initial_pump=0.46):
        self.steps = 0
        self.initial_pump = initial_pump

    def reset(self, seed=None):
        assert seed == 0

    def act(self, observation, context):
        assert set(context) == {"reference", "physical_time", "step_index"}
        return np.array([self.initial_pump + self.steps * 0.01, 0.2, 0.2, 0.2], dtype=np.float32)

    def act_adapting(self, observation, context):
        action = self.act(observation, context)
        action[1] = 0.3
        return action

    def observe(self, *, observation, action, reward, next_observation, terminated, truncated):
        assert action[1] == pytest.approx(0.3)
        self.steps += 1

    def metadata(self):
        return {"steps": self.steps}


@pytest.fixture
def plan(monkeypatch):
    tracking = SCENARIO.benchmarks["tracking"]

    def short_case(model, rng):
        return replace(tracking.episode_factory(model, rng), horizon=3, terminal_at_horizon=True)

    scenario = replace(SCENARIO, benchmarks={"tracking": replace(tracking, horizon=3, episode_factory=short_case)})
    monkeypatch.setattr(_online_protocol, "get_scenario", lambda name: scenario)
    return {
        "kind": "online_adaptation", "scenario": "three_tank",
        "devices": {"train": [], "development": [], "test": [{"id": "T1", "parameters": {}}]},
        "budget_steps": 5, "checkpoints": [0, 2, 5],
        "adaptation": [{"benchmark": "tracking", "seeds": [2, 3]}],
        "test": [{"benchmark": "tracking", "seeds": [4, 5]}],
    }


def test_online_snapshot_scores_and_physical_gains(plan):
    policies = {"one": Learner(), "two": Learner(initial_pump=0.52)}
    plan["devices"]["test"].append({"id": "T2", "parameters": {"area": [0.095] * 3}})
    report = evaluate(protocol=plan, policies=policies)
    assert all(policy.steps == 0 for policy in policies.values())
    assert len(report["adaptation"]) == 4
    for deployment in report["adaptation"]:
        assert deployment["steps"] == 5 and not deployment["interlock"]
        assert [window["steps"] for window in deployment["windows"]] == [3, 2]
        assert deployment["windows"][1]["budget_truncated"]
    assert len(report["cases"]) == 24
    physical_cases = {}
    for row in report["cases"]:
        policy = policies[row["policy"]]
        evaluation = row["evaluation"]["evaluations"][row["policy"]]
        assert evaluation["environment"]["benchmark"] == "tracking"
        assert evaluation["environment"]["parameters"]["area"] == [0.09 if row["device"] == "T1" else 0.095] * 3
        assert [metric["name"] for metric in evaluation["ranking_metrics"]] == ["unsafe_rate", "return"]
        assert evaluation["policy"]["steps"] == row["checkpoint"]
        episode = evaluation["episodes"][0]
        key = row["device"], row["seed"]
        assert physical_cases.setdefault(key, episode["episode_spec"]) == episode["episode_spec"]
        trajectory = episode["trajectory"]
        for action in trajectory["commanded_action"]:
            assert action[0] == pytest.approx(policy.initial_pump + 0.01 * row["checkpoint"])
            assert action[1] == pytest.approx(0.2)
        mae_mm = np.mean(np.abs(np.array(trajectory["output"]) - trajectory["reference"])) * 1000
        assert row["mean_mae_mm"] == pytest.approx(mae_mm)
        baseline = next(r for r in report["cases"] if r["policy"] == row["policy"]
                        and r["device"] == row["device"] and r["seed"] == row["seed"] and r["checkpoint"] == 0)
        assert row["improvement_mm"] == pytest.approx(baseline["mean_mae_mm"] - mae_mm)
    assert report["across_devices"][-1]["devices_reached"] == 2


def test_scoring_cutoff_and_hard_stop_leave_unavailable_gains(plan, monkeypatch):
    limited = evaluate(protocol=plan, policies={"learner": Learner()}, max_steps=1)
    assert limited["adaptation"][0]["steps"] == 5
    assert all(row["improvement_mm"] is None and not row["complete"] for row in limited["cases"])

    monkeypatch.setattr(ThreeTankModel, "constraint_costs", lambda *args: {"test_trip": 1.0})
    tripped = evaluate(protocol=plan, policies={"learner": Learner()})
    assert tripped["adaptation"][0]["steps"] == 1
    assert tripped["adaptation"][0]["interlock"]
    assert tripped["adaptation"][0]["missing_checkpoints"] == [2, 5]
    assert tripped["summary"][0]["interlocks"] == 2
    assert tripped["across_devices"][-1]["improvement_mm"] is None


@pytest.mark.parametrize("labels", [("one",), ("one", "two")])
def test_exported_curve_matches_each_checkpoint_score(plan, tmp_path, labels):
    policies = {label: Learner(initial_pump=0.46 + 0.06 * i) for i, label in enumerate(labels)}
    report = evaluate(protocol=plan, policies=policies, output=tmp_path)
    curve = report["adaptation_curve"]
    assert curve["checkpoints"] == [0, 2, 5]
    assert curve["test_devices"] == 1 and curve["probes_per_device"] == 2
    panel, = curve["panels"]
    assert panel["unit"] == "mm"
    for label in labels:
        expected = [row["mean_mae_mm"] for row in report["across_devices"] if row["policy"] == label]
        assert panel["series"][label] == pytest.approx(expected)
    assert json.loads((tmp_path / "protocol.json").read_text())["adaptation_curve"] == curve
    assert (tmp_path / "adaptation-curve.png").read_bytes().startswith(b"\x89PNG")
    if len(labels) == 2:
        assert "adaptation-curve.png" in (tmp_path / "comparison.md").read_text(encoding="utf-8")


def test_device_and_physical_case_overlap_rejected(plan):
    plan["devices"]["train"].append({"id": "T0", "parameters": {"area": [0.09] * 3}})
    with pytest.raises(ValueError, match="same physical device"):
        evaluate(protocol=plan, policies={"learner": Learner()})
    plan["devices"]["train"].clear()
    plan["test"][0]["seeds"] = [2]
    with pytest.raises(ValueError, match="duplicate physical episode"):
        evaluate(protocol=plan, policies={"learner": Learner()})


def test_budget_cannot_exceed_adaptation_windows(plan):
    plan["budget_steps"] = 7
    plan["checkpoints"] = [0, 7]
    with pytest.raises(ValueError, match="interaction budget"):
        evaluate(protocol=plan, policies={"learner": Learner()})
