"""Dispatch reproducible platform protocols through the public evaluate workflow."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from types import FunctionType

from gymnasium import Env

from aiogym.core.io import jsonable, write_json

from ._evaluation_report import _prepare_output_directory


def _copy_policy(policy):
    """Copy persistent parameters and transient state before independent use.

    A snapshot adapter owns the isolation of its mutable state. Plain Python
    functions used as policies must be stateless.
    """
    if isinstance(policy, str) or isinstance(getattr(policy, "env", None), Env):
        raise TypeError("protocol policies must be supplied independently of the test environment")
    snapshot = getattr(policy, "snapshot", None)
    copied = deepcopy(policy) if snapshot is None else snapshot()
    if copied is policy and not isinstance(policy, FunctionType):
        raise ValueError("policy snapshot must return an independent copy")
    return copied


def _export_protocol(output, panels, *, title, note=None, report=None):
    """Publish scores and their figures together after all renders succeed."""
    directory = _prepare_output_directory(output)
    with tempfile.TemporaryDirectory(prefix=".protocol-", dir=directory.parent) as temporary:
        pending = Path(temporary)
        if report is not None:
            write_json(pending / "protocol.json", report)
            if "adaptation_curve" in report:
                from ._adaptation_curve import write_adaptation_curve

                write_adaptation_curve(pending / "adaptation-curve.png", report["adaptation_curve"])
        if panels is not None:
            from ._protocol_comparison_plot import write_comparison

            write_comparison(pending, panels, title=title, note=note)
        os.replace(pending, directory)


def _evaluate_protocol(protocol, policies, max_steps, output, reference_policy):
    if reference_policy is None:
        reference_policy = next(iter(policies))
    elif not isinstance(reference_policy, str) or reference_policy not in policies:
        raise ValueError("reference_policy must name a supplied controller")
    if isinstance(protocol, (str, Path)):
        with Path(protocol).open(encoding="utf-8") as stream:
            protocol = json.load(stream)
    if not isinstance(protocol, Mapping):
        raise TypeError("protocol must be a JSON object or a JSON file path")
    manifest = jsonable(protocol)
    kind = manifest.get("kind")
    if kind in ("shared_control", "cross_scene_generalization"):
        from ._scene_protocols import run_scene_protocol as run

        fields = {"train", "development", "test"}
    elif kind == "online_adaptation":
        from ._online_protocol import run_online_protocol as run

        fields = {"scenario", "devices", "adaptation", "test", "budget_steps", "checkpoints"}
    else:
        raise ValueError(f"unknown protocol kind: {kind!r}")
    unknown = manifest.keys() - fields - {"kind"}
    if unknown:
        raise ValueError(f"unknown {kind} protocol fields: {sorted(unknown)}")
    directory = None if output is None else _prepare_output_directory(output)
    report = {
        "schema_version": "aiogym.protocol-evaluation.v1",
        "protocol": manifest,
        "max_steps": max_steps,
        **run(manifest, policies, max_steps),
    }
    if kind == "online_adaptation":
        from ._adaptation_curve_data import build_adaptation_curve

        report["adaptation_curve"] = build_adaptation_curve(report)
    if len(policies) > 1:
        from ._protocol_comparison import build_comparison

        report["comparison"] = build_comparison(report, reference_policy)
    if directory is not None:
        titles = {
            "shared_control": "共享控制的控制器对比",
            "cross_scene_generalization": "跨场景泛化的控制器对比",
            "online_adaptation": "在线适配后的控制器对比",
        }
        note = ("[查看各交互步数的独立评分误差](adaptation-curve.png)"
                if kind == "online_adaptation" else None)
        _export_protocol(directory, report.get("comparison"), title=titles[kind], note=note, report=report)
    return report
