"""Exercise the two public evaluate modes and protocol report round trips."""

import json

import pytest

import aiogym


def fixed_action(observation):
    return [0.4, 0.4]


def test_json_protocol_and_export_preserve_cases(tmp_path):
    manifest = {"kind": "cross_scene_generalization"}
    for role, scene in [("train", "heater"), ("development", "hvac"), ("test", "cstr")]:
        manifest[role] = [{"scenario": scene, "benchmark": "tracking", "seeds": [17]}]
    config = tmp_path / "cases.json"
    config.write_text(json.dumps(manifest), encoding="utf-8")
    output = tmp_path / "score"
    result = aiogym.evaluate(protocol=config, policies={"fixed": fixed_action}, max_steps=2, output=output)
    assert result["protocol"] == manifest
    assert json.loads((output / "protocol.json").read_text()) == result
    episode = result["cases"][0]["evaluation"]["evaluations"]["fixed"]["episodes"][0]
    assert len(episode["trajectory"]["output"]) == 2
    with pytest.raises(FileExistsError):
        aiogym.evaluate(protocol=config, policies={"fixed": fixed_action}, max_steps=2, output=output)
    with pytest.raises(TypeError, match="independently"):
        aiogym.evaluate(protocol=config, policies={"per_scene": "mpc"}, max_steps=2)


def test_protocol_and_environment_arguments_cannot_be_mixed():
    with aiogym.make_env("heater", benchmark="tracking") as env:
        with pytest.raises(ValueError, match="environments and seeds"):
            aiogym.evaluate(protocol={}, env=env, policies={"fixed": fixed_action})
        result = aiogym.evaluate(env=env, policies={"hold": "hold"}, seeds=[19], max_steps=1)
        assert result["seeds"] == [19]
        assert result["schema_version"] == "aiogym.evaluation.v7"
    with pytest.raises(ValueError, match="environments and seeds"):
        aiogym.evaluate(protocol={}, seeds=[0], policies={"fixed": fixed_action})
    with pytest.raises(ValueError, match="unknown protocol kind"):
        aiogym.evaluate(protocol={"kind": "other"}, policies={"fixed": fixed_action})


def test_multi_controller_export_uses_named_reference_and_leaves_censored_scores_blank(tmp_path):
    protocol = {"kind": "cross_scene_generalization"}
    for role, scenario in [("train", "heater"), ("development", "hvac"), ("test", "cstr")]:
        protocol[role] = [{"scenario": scenario, "benchmark": "tracking", "seeds": [17]}]
    policies = {"candidate": fixed_action, "reference": fixed_action}
    with pytest.raises(ValueError, match="reference_policy"):
        aiogym.evaluate(protocol=protocol, policies=policies, reference_policy="absent")
    report = aiogym.evaluate(protocol=protocol, policies=policies, reference_policy="reference",
                             output=tmp_path, max_steps=2)
    panel, = report["comparison"]
    assert panel["reference"] == "reference"
    assert [row["controller"] for row in panel["rows"]] == list(policies)
    assert all(row["gap"] is None for row in panel["rows"])
    assert json.loads((tmp_path / "protocol.json").read_text())["comparison"] == [panel]
    markdown = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert "| candidate |" in markdown and "comparison.png" in markdown
    assert (tmp_path / "comparison.png").read_bytes().startswith(b"\x89PNG")


def test_failed_comparison_export_leaves_no_partial_protocol_report(tmp_path, monkeypatch):
    from aiogym.workflows import _protocol_comparison_plot
    from aiogym.workflows.protocols import _export_protocol

    def fail_after_first_file(directory, *args, **kwargs):
        (directory / "comparison.png").touch()
        raise RuntimeError("render failed")

    monkeypatch.setattr(_protocol_comparison_plot, "write_comparison", fail_after_first_file)
    with pytest.raises(RuntimeError, match="render failed"):
        _export_protocol(tmp_path / "score", [], title="test", report={"completed": True})
    assert list((tmp_path / "score").iterdir()) == []
