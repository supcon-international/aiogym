from __future__ import annotations

import json

import gymnasium as gym
import pytest
from rich.cells import cell_len

import aiogym
from aiogym.core._information_display import InformationDict
from aiogym.core.information import EnvironmentInformation


@pytest.mark.parametrize("query,container", [
    (aiogym.list_parameters, tuple),
    (aiogym.list_observations, dict),
    (aiogym.list_info, dict),
])
def test_information_snapshots_display_without_changing_data(query, container, monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "80")
    snapshot = query("heater")
    assert capsys.readouterr().out == ""
    assert isinstance(snapshot, container)
    data = json.dumps(snapshot, allow_nan=False)
    print(snapshot)
    output = capsys.readouterr().out
    assert output.strip() == repr(snapshot)
    assert len(output.splitlines()) > 1
    assert max(map(cell_len, output.splitlines())) <= 80
    assert "<table" in snapshot._repr_html_()
    assert json.dumps(snapshot, allow_nan=False) == data


@pytest.mark.parametrize("width", [40, 80, 120])
def test_information_wraps_long_unicode_and_literal_metadata(width, monkeypatch):
    monkeypatch.setenv("COLUMNS", str(width))
    name = "very_long_observation_name_" * 5
    description = "温度测量 [bold]literal[/bold] <script>alert('x')</script> & bounds\nsecond line"
    snapshot = InformationDict({name: {
        "unit": "温度", "description": description, "index": 0,
        "source": name, "normalization": "value / 100", "physical_unit": "degC",
        "low": 0, "high": 1, "kind": "measurement",
    }})
    output = str(snapshot)
    assert max(map(cell_len, output.splitlines())) <= width
    assert name in "".join(output.split())
    assert "温度" in output
    assert "[bold]literal[/bold]" in "".join(output.split())
    html = snapshot._repr_html_()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html and "&amp; bounds" in html
    assert "overflow-wrap:anywhere" in html


def test_environment_description_has_displayable_sections():
    with aiogym.make_env("heater") as env:
        report = env.describe()
        assert "<h3>Observations</h3>" in report._repr_html_()
        assert "<table" in report["parameters"]._repr_html_()
        assert env.parameters == dict(env.parameters)


def test_description_reads_the_outer_interface_once_and_honors_wrapper_properties():
    class ChannelView(EnvironmentInformation, gym.Wrapper):
        reads = 0

        def policy_interface(self):
            self.reads += 1
            interface = self.env.policy_interface()
            interface["observation"][0]["name"] = "outer_sensor"
            return interface

        @property
        def actions(self):
            return {"valve": {"label": "external actuator"}}

    with ChannelView(aiogym.make_env("heater")) as env:
        report = env.describe()
        assert env.reads == 1
        assert report["actions"] == env.actions
        assert "outer_sensor" in report["observations"]
