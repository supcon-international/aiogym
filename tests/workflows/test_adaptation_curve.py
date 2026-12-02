from aiogym.workflows._adaptation_curve_data import build_adaptation_curve


def _report(channels):
    def row(policy, checkpoint, values):
        return {"policy": policy, "checkpoint": checkpoint,
                "output_mae": dict(zip(("a", "b"), values, strict=True))}

    return {
        "protocol": {
            "scenario": "test", "devices": {"test": [{"id": "t1"}, {"id": "t2"}]},
            "test": [{"seeds": [1, 2]}, {"seeds": [3]}], "checkpoints": [0, 10, 20],
        },
        "cases": [{"evaluation": {"trajectory_schema": {"output": channels}}}],
        "across_devices": [
            row("first", 20, (0.002, 0.4)), row("first", 0, (0.004, 0.8)),
            row("first", 10, (None, None)), row("second", 0, (0.003, 0.3)),
            row("second", 10, (0.002, 0.2)), row("second", 20, (None, None)),
        ],
    }


def test_common_length_axis_uses_mm_and_declared_checkpoint_order():
    report = _report([{"name": "a", "unit": "m"}, {"name": "b", "unit": "cm"}])
    curve = build_adaptation_curve(report)
    assert (curve["test_devices"], curve["probes_per_device"]) == (2, 3)
    assert curve["checkpoints"] == [0, 10, 20]
    panel, = curve["panels"]
    assert panel["unit"] == "mm"
    assert panel["series"] == {"first": [6.0, None, 3.0], "second": [3.0, 2.0, None]}


def test_different_outputs_keep_native_units_and_score_gaps():
    report = _report([{"name": "a", "unit": "K"}, {"name": "b", "unit": "mol/L"}])
    a, b = build_adaptation_curve(report)["panels"]
    assert (a["label"], a["unit"], a["series"]["first"]) == ("a", "K", [0.004, None, 0.002])
    assert (b["label"], b["unit"], b["series"]["second"]) == ("b", "mol/L", [0.3, 0.2, None])
