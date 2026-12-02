import pytest

from aiogym.workflows._protocol_comparison_plot import _markdown

from aiogym.workflows._protocol_comparison import build_comparison


def scene_report():
    summary = {}
    evaluations = {}
    for label, safe, success, cm in [("ref", 1, 0.75, 1.25), ("other", 1, 0.50, 1.60)]:
        rates = {"safe_completion": safe, "control_success": success}
        summary[label] = {**rates, "by_scenario": {"tank": rates}}
        evaluations[label] = {"episodes": [{
            "terminated": False, "truncated": True, "length": 2, "episode_spec": {"horizon": 2},
            "metrics": rates, "trajectory": {"output": [[2 * cm], [0.]], "reference": [[0.], [0.]]},
        }]}
    return {
        "protocol": {"kind": "shared_control"}, "summary": summary,
        "cases": [{"scenario": "tank", "evaluation": {"evaluations": evaluations, "trajectory_schema": {
            "output": [{"name": "level", "unit": "cm"}],
        }}}],
    }


def test_scene_contrasts_keep_units_and_own_frozen_blank():
    report = scene_report()
    macro, tank = build_comparison(report, "ref")
    assert macro["rows"][1]["gap"] == -25
    assert macro["rows"][1]["error_mm"] is None
    assert tank["rows"][1]["error_mm"] == 16.0
    assert tank["rows"][1]["gap"] == 3.5
    assert tank["rows"][1]["frozen_gain_mm"] is None
    assert build_comparison(report, "other")[1]["rows"][0]["gap"] == -3.5
    with pytest.raises(ValueError, match="comparison reference"):
        build_comparison(report, "absent")
    report["cases"][0]["evaluation"]["evaluations"]["ref"]["episodes"][0]["length"] = 1
    assert all(row["gap"] is None for row in build_comparison(report, "ref")[1]["rows"])


def online_report(unit="m"):
    conditions = [10, 11]
    cases, totals = [], []
    for label, error, gain, success in [("ref", 11.0, 0.0, 1), ("other", 15.0, None, 0)]:
        totals.append({"checkpoint": 4, "policy": label, "mean_mae_mm": error, "improvement_mm": gain})
        for seed in conditions:
            cases.append({
                "device": "A", "benchmark": "tracking", "seed": seed, "checkpoint": 4, "policy": label,
                "complete": True, "interlock": False, "evaluation": {
                    "trajectory_schema": {"output": [{"name": "pv", "unit": unit}]},
                    "evaluations": {label: {"episodes": [{"metrics": {"control_success": success},
                                                         "episode_spec": {"seed": seed}, "episode_parameters": {},
                                                         "runtime_variation": {}}]}},
                },
            })
    return {"protocol": {"kind": "online_adaptation", "scenario": "tank", "budget_steps": 4,
                         "devices": {"test": [{"id": "A"}]}, "test": [{"benchmark": "tracking", "seeds": conditions}]},
            "cases": cases, "across_devices": totals}


def test_online_final_cohort_uses_same_budget_and_distinguishes_two_gaps():
    report = online_report()
    panel, = build_comparison(report, "ref")
    assert panel["rows"][1] == {"controller": "other", "safe_completion": 1, "control_success": 0,
                                "error_mm": 15.0, "gap": 4.0, "frozen_gain_mm": None}
    lost = report["cases"].pop()
    panel, = build_comparison(report, "ref")
    other = panel["rows"][1]
    assert other["safe_completion"] is None and other["gap"] is None
    report["cases"].append(lost)
    lost.update(complete=False, interlock=True)
    other = build_comparison(report, "ref")[0]["rows"][1]
    assert other["safe_completion"] == 0.5 and other["error_mm"] is None and other["gap"] is None
    lost["interlock"] = False
    assert build_comparison(report, "ref")[0]["rows"][1]["safe_completion"] is None


def test_online_non_length_uses_success_percentage_points():
    panel, = build_comparison(online_report(unit="K"), "ref")
    assert panel["metric"] == "control_success_pp"
    assert panel["rows"][1]["gap"] == -100 and panel["rows"][1]["error_mm"] is None


def test_online_shared_seed_with_different_device_parameters_rejected():
    report = online_report()
    episode = report["cases"][-1]["evaluation"]["evaluations"]["other"]["episodes"][0]
    episode["episode_parameters"] = {"valve": 8}
    with pytest.raises(ValueError, match="differs between controllers"):
        build_comparison(report, "ref")


def test_table_keeps_one_row_per_controller_across_cohorts_and_leaves_missing_gain_empty():
    panel, = build_comparison(online_report(), "ref")
    table = _markdown([dict(panel, short_name="A"), dict(panel, short_name="B")], "Comparison", None)
    rows = [line for line in table.splitlines() if line.startswith(("| ref |", "| other |"))]
    assert len(rows) == 2
    assert rows[1].endswith("  |")
    assert rows[1].count("+4.0000") == 2
