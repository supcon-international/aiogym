"""Physical tracking errors on the held-out probes at each device budget."""

from collections import defaultdict

from ._protocol_comparison import _channels_mm, _length_outputs


def build_adaptation_curve(report):
    protocol = report["protocol"]
    checkpoints = protocol["checkpoints"]
    devices = len(protocol["devices"]["test"])
    rows = defaultdict(dict)
    for row in report["across_devices"]:
        rows[row["policy"]][row["checkpoint"]] = row

    def series(metric):
        return {
            label: [metric(scores[step]) for step in checkpoints]
            for label, scores in rows.items()
        }

    first_case = report["cases"][0]
    channels = first_case["evaluation"]["trajectory_schema"]["output"]
    factors = _length_outputs(first_case)
    if factors:
        all_metres = all(factor == 1000 for factor in factors.values())

        def mean_mm(row):
            if all_metres:
                return row["mean_mae_mm"]
            return _channels_mm(row["output_mae"], factors)

        panels = [{"label": "Mean absolute tracking error", "unit": "mm", "series": series(mean_mm)}]
    else:
        panels = [
            {"label": channel["name"], "unit": channel.get("unit", ""),
             "series": series(lambda row, name=channel["name"]: row["output_mae"][name])}
            for channel in channels
        ]
    return {
        "scenario": protocol["scenario"], "checkpoints": checkpoints,
        "test_devices": devices, "probes_per_device": sum(len(group["seeds"]) for group in protocol["test"]),
        "panels": panels,
    }
