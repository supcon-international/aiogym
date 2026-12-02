"""Controller-level contrasts for matched platform evaluation results."""

from collections import defaultdict
from statistics import fmean

import numpy as np


_MM_PER_UNIT = {"mm": 1.0, "cm": 10.0, "m": 1000.0}


def _row(controller, safe, success, error=None, gain=None):
    return {"controller": controller, "safe_completion": safe, "control_success": success,
            "error_mm": error, "frozen_gain_mm": gain}


def _panel(name, reference, metric, rows):
    column, scale = ("error_mm", 1) if metric == "mae_mm" else ("control_success", 100)
    values = {row["controller"]: row[column] for row in rows}
    if reference not in values:
        raise ValueError(f"unknown comparison reference {reference!r}")
    base = values[reference]
    for row in rows:
        value = row[column]
        row["gap"] = None if value is None or base is None else scale * (value - base)
    return {"name": name, "reference": reference, "metric": metric, "rows": rows}


def _length_outputs(case):
    outputs = case["evaluation"]["trajectory_schema"]["output"]
    if outputs and all(channel.get("unit") in _MM_PER_UNIT for channel in outputs):
        return {channel["name"]: _MM_PER_UNIT[channel["unit"]] for channel in outputs}
    return None


def _scene_error(cases, label, factors):
    errors = []
    for case in cases:
        for episode in case["evaluation"]["evaluations"][label]["episodes"]:
            if (episode["metrics"].get("safe_completion") != 1
                    or episode["length"] != episode["episode_spec"]["horizon"]
                    or not (episode["terminated"] or episode["truncated"])):
                return None
            trajectory = episode["trajectory"]
            errors.append(np.mean(np.abs(np.subtract(trajectory["output"], trajectory["reference"])) * factors))
    return fmean(errors)


def _scene_panels(report, reference):
    summary = report["summary"]
    panels = [_panel("测试场景等权平均", reference, "control_success_pp", [
        _row(label, stats["safe_completion"], stats["control_success"]) for label, stats in summary.items()
    ])]
    by_scene = defaultdict(list)
    for case in report["cases"]:
        by_scene[case["scenario"]].append(case)
    for scenario, cases in by_scene.items():
        units = _length_outputs(cases[0])
        if units is None or any(_length_outputs(case) != units for case in cases[1:]):
            continue
        factors = list(units.values())
        rows = []
        for label, stats in summary.items():
            rates = stats["by_scenario"][scenario]
            rows.append(_row(label, rates["safe_completion"], rates["control_success"],
                             _scene_error(cases, label, factors)))
        panels.append(_panel(f"{scenario} · 全程跟踪误差", reference, "mae_mm", rows))
    return panels


def _online_panel(report, reference):
    protocol = report["protocol"]
    budget = protocol["budget_steps"]
    expected = {(device["id"], group["benchmark"], seed)
                for device in protocol["devices"]["test"]
                for group in protocol["test"] for seed in group["seeds"]}
    final_cases = defaultdict(dict)
    physical_cases = {}
    for case in report["cases"]:
        key = (case["device"], case["benchmark"], case["seed"])
        if key not in expected:
            raise ValueError(f"unexpected scoring case {key!r}")
        episode = case["evaluation"]["evaluations"][case["policy"]]["episodes"][0]
        identity = (episode["episode_spec"], episode["episode_parameters"], episode["runtime_variation"])
        if physical_cases.setdefault(key, identity) != identity:
            raise ValueError(f"scoring case {key!r} differs between controllers or checkpoints")
        if case["checkpoint"] != budget:
            continue
        scores = final_cases[case["policy"]]
        if key in scores:
            raise ValueError(f"duplicate scoring case {key!r}")
        scores[key] = case

    units = _length_outputs(report["cases"][0])
    rows = []
    for stats in report["across_devices"]:
        if stats["checkpoint"] != budget:
            continue
        label = stats["policy"]
        cases = final_cases[label]
        if cases.keys() != expected or any(not (c["complete"] or c["interlock"]) for c in cases.values()):
            rows.append(_row(label, None, None))
            continue
        # Every declared device has exactly the same number of test cases.
        safe = fmean(case["complete"] for case in cases.values())
        successes = [case["evaluation"]["evaluations"][label]["episodes"][0]["metrics"].get("control_success")
                     for case in cases.values()]
        success = None if None in successes else fmean(successes)
        error = gain = None
        if units and safe == 1:
            if all(factor == 1000 for factor in units.values()):
                error, gain = stats["mean_mae_mm"], stats["improvement_mm"]
            else:
                error = _channels_mm(stats["output_mae"], units)
                gain = _channels_mm(stats["improvement_by_output"], units)
        rows.append(_row(label, safe, success, error, gain))
    metric = "mae_mm" if units else "control_success_pp"
    return _panel(f"{protocol['scenario']} · 适配 {budget} 步后", reference, metric, rows)


def _channels_mm(values, units):
    if any(values.get(name) is None for name in units):
        return None
    return fmean(values[name] * factor for name, factor in units.items())


def build_comparison(report, reference):
    """Report signed controller minus reference gaps at the declared test endpoint."""
    if report["protocol"]["kind"] == "online_adaptation":
        return [_online_panel(report, reference)]
    return _scene_panels(report, reference)
