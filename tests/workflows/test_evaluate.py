from __future__ import annotations

import copy
import importlib
import json
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest

from aiogym import environment_metadata, evaluate, make_controller, make_env, plot_training_curve
from aiogym.workflows._plots import (
    _comparison_figure,
    _training_figure,
)
from aiogym.workflows.evaluate import _validation_rows, _validation_summary
from aiogym.workflows.train import (
    _is_better_training_evaluation,
    _TrainingEvaluationRecorder,
    _resume_history,
    _validate_curve,
)


def _plot_report(scenario, *, benchmark=None, seeds=(0,)):
    """Reuse one short hold trajectory; plot cases supply their own metrics."""
    env = make_env(scenario, benchmark=benchmark)
    try:
        template = evaluate(env=env, policies={"policy": "hold"}, seeds=(0,), max_steps=2)["evaluations"]["policy"]
    finally:
        env.close()
    report = {
        "environment": template["environment"],
        "trajectory_schema": template["trajectory_schema"],
        "seeds": list(seeds),
        "trajectory_seed": seeds[0],
        "evaluations": {},
    }
    for label in ("pid", "hold"):
        evaluation = copy.deepcopy(template)
        evaluation["policy"] = {"id": label}
        evaluation["seeds"] = list(seeds)
        evaluation["episodes"] = [
            {**copy.deepcopy(template["episodes"][0]), "seed": seed} for seed in seeds
        ]
        report["evaluations"][label] = evaluation
    return report


def test_validation_summary_includes_all_cases_in_returns_and_rates():
    episodes = [{
        "return": value, "length": 200,
        "terminated": index == 3, "truncated": True,
        "episode_spec": {"horizon": 200},
        "metrics": {"safe_completion": float(index != 3),
                    "control_success": float(index < 2)},
    } for index, value in enumerate([-1, -2, -4, -100])]
    summary = _validation_summary(episodes)
    assert summary["safe_completion"] == 0.75
    assert summary["control_success"] == 0.5
    assert summary["mean_return"] == -26.75
    assert summary["median_return"] == -3
    assert summary["p10_return"] == pytest.approx(-71.2)


@pytest.mark.parametrize("metrics", [
    {"safe_completion": 0}, {"control_success": 0},
    {"safe_completion": -1, "control_success": 0},
    {"safe_completion": 0, "control_success": 1},
    {"safe_completion": 1, "control_success": 0.5},
    {"safe_completion": 1, "control_success": float("nan")},
    {"safe_completion": 1, "control_success": True},
])
def test_validation_summary_requires_valid_control_metrics(metrics):
    with pytest.raises(ValueError, match="validation"):
        _validation_summary([{"return": -2, "length": 100, "metrics": metrics}])


def test_training_evaluation_prioritizes_safety():
    safe = {
        "safe_completion": 1.0,
        "control_success": 0.0,
        "mean_return": -200.0,
    }
    unsafe = {
        "safe_completion": 0.5,
        "control_success": 0.5,
        "mean_return": -50.0,
    }
    assert not _is_better_training_evaluation(unsafe, safe)
    assert _is_better_training_evaluation(safe, unsafe)


def test_training_evaluation_prioritizes_control_success_before_return():
    best = {
        "safe_completion": 1.0,
        "control_success": 0.5,
        "mean_return": -10.0,
    }
    candidate = {**best, "control_success": 0.55, "mean_return": -100.0}
    assert _is_better_training_evaluation(candidate, best)
    assert not _is_better_training_evaluation(best, candidate)


def test_training_evaluation_uses_mean_return_to_break_rate_ties():
    best = {
        "safe_completion": 0.5,
        "control_success": 0.0,
        "episode_length": 600.0,
        "mean_return": -10.0,
        "median_return": -2.0,
        "p10_return": -20.0,
    }
    candidate = {
        **best, "episode_length": 100.0, "mean_return": -9.0,
        "median_return": -5.0, "p10_return": -25.0,
    }
    assert _is_better_training_evaluation(candidate, best)
    assert not _is_better_training_evaluation(best, candidate)


def test_training_evaluation_equal_scores_keep_existing_checkpoint():
    best = {
        "safe_completion": 0.5,
        "control_success": 0.25,
        "episode_length": 100.0,
        "mean_return": -10.0,
        "median_return": -10.0,
        "p10_return": -20.0,
    }
    candidate = {**best, "episode_length": 600.0, "median_return": -5.0, "p10_return": -15.0}
    assert not _is_better_training_evaluation(candidate, best)
    assert not _is_better_training_evaluation(best, candidate)
    assert _is_better_training_evaluation(candidate, None)


def test_training_recorder_saves_only_improved_validation_candidates(tmp_path, monkeypatch):
    module = importlib.import_module("aiogym.workflows.train")
    batches = []
    for safe_count, success_count, value in (
        (10, 10, 0), (20, 0, -20), (20, 10, -30),
        (20, 10, -25), (20, 10, -26), (20, 10, -25),
    ):
        batches.append({"episodes": [{
            "seed": 1000 + index, "return": value, "length": 40,
            "terminated": index >= safe_count, "truncated": True,
            "episode_spec": {"horizon": 40}, "episode_family": "interior",
            "episode_parameters": {}, "runtime_variation": {},
            "metrics": {"safe_completion": float(index < safe_count),
                        "control_success": float(index < success_count),
                        "constraint_violations": int(index >= safe_count),
                        "settling_time": 0 if index < success_count else 40},
        } for index in range(20)]})
    evaluations = iter(batches)
    saved_steps = []
    monkeypatch.setattr(module, "_evaluate", lambda **kwargs: next(evaluations))
    monkeypatch.setattr(
        module, "save_checkpoint",
        lambda *args, **kwargs: saved_steps.append(kwargs["training"]["completed_steps"]),
    )
    env = SimpleNamespace(unwrapped=SimpleNamespace(control_dt=1.0,
        reward=SimpleNamespace(success_criterion="Test criterion")))
    monkeypatch.setattr(module, "environment_metadata", lambda env: {})
    recorder = _TrainingEvaluationRecorder(
        backend=SimpleNamespace(policy=lambda *args, **kwargs: object()),
        model=object(), env=env, checkpoint_env=env, evaluate_every=1,
        seeds=range(1000, 1020), best_checkpoint=tmp_path / "best" / "model.zip",
        initial_steps=0, checkpoint_state=lambda step: {"completed_steps": step},
        checkpoint_history=lambda **kwargs: None,
    )
    recorder.start()
    for step in range(1, len(batches)):
        recorder._evaluate(step)
    history = recorder.payload()
    assert saved_steps == [0, 1, 2, 3]
    assert history["best_step"] == 3
    assert history["best_safe_completion"] == 1
    assert history["best_control_success"] == 0.5
    assert history["best_mean_return"] == -25


def test_evaluate_preserves_seed_order_and_aggregates_metrics():
    env = make_env("quadruple")
    try:
        result = evaluate(
            env=env,
            policies={"policy": "pid"},
            seeds=(4, 3),
            max_steps=4,
        )["evaluations"]["policy"]
        observation, _ = env.reset(seed=20)
        assert observation.shape == env.observation_space.shape
    finally:
        env.close()

    assert result["schema_version"] == "aiogym.evaluation.v6"
    assert result["ranking_metrics"] == [
        {"name": "return", "direction": "maximize", "aggregate": "mean"}
    ]
    assert [row["seed"] for row in result["episodes"]] == [4, 3]
    assert [row["length"] for row in result["episodes"]] == [4, 4]
    assert set(result["aggregate"]["episode_return"]) == {
        "mean",
        "std",
        "median",
        "mad",
        "min",
        "max",
    }
    returns = np.asarray([row["return"] for row in result["episodes"]])
    assert result["aggregate"]["episode_return"] == pytest.approx(
        {
            "mean": float(returns.mean()),
            "std": float(returns.std()),
            "median": float(np.median(returns)),
            "mad": float(np.median(np.abs(returns - np.median(returns)))),
            "min": float(returns.min()),
            "max": float(returns.max()),
        }
    )
    assert result["aggregate"]["episode_length"] == {
        "mean": 4.0,
        "std": 0.0,
        "median": 4.0,
        "mad": 0.0,
        "min": 4.0,
        "max": 4.0,
    }
    assert "tracking_ise" in result["aggregate"]
    assert result["return_distribution"] == pytest.approx(returns.tolist())
    assert result["episodes"][0]["trajectory"]["physical_time"] == pytest.approx(
        [1.0, 2.0, 3.0, 4.0]
    )
    assert len(result["episodes"][0]["trajectory"]["true_state"]) == 4
    assert result["trajectory_schema"]["output"][0]["name"] == "lower_tank_1_level"
    assert result["trajectory_schema"]["time_unit"] == "s"
    assert result["trajectory_schema"]["output"][0]["low"] == 0.0
    assert result["trajectory_schema"]["output"][0]["high"] == 20.0


def test_evaluate_single_policy_keeps_full_result_with_optional_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "evaluation"
    with make_env("quadruple") as env:
        result = evaluate(env=env, policies={"hold": "hold"}, seeds=(1, 2), max_steps=2)
        assert list(tmp_path.iterdir()) == []
        exported = evaluate(env=env, policies={"hold": "hold"}, seeds=(1, 2),
                            max_steps=2, output=output)
        assert exported == result
        with pytest.raises(FileExistsError, match="non-empty directory"):
            evaluate(env=env, policies={"hold": "hold"}, seeds=(1,), output=output)
    assert result["schema_version"] == "aiogym.evaluation.v7"
    assert result["ordering"] == ["hold"]
    assert "trajectory_archive" not in result
    assert all("trajectory" in row for row in result["evaluations"]["hold"]["episodes"])
    report = json.loads((output / "comparison.json").read_text())
    assert report["schema_version"] == "aiogym.comparison.v7"
    assert len(report["trajectory_archive"]["entries"]) == 2
    assert "trajectory" not in report["evaluations"]["hold"]["episodes"][1]
    svg = (output / "comparison.svg").read_text()
    assert "single policy" in svg
    ET.fromstring(svg)
    assert sorted(p.name for p in output.iterdir()) == [
        "comparison.json", "comparison.svg", "trajectories.npz",
    ]


@pytest.mark.parametrize(
    ("seeds", "error"),
    [
        ((), ValueError),
        ((1, 1), ValueError),
        ((True,), TypeError),
        ((-1,), ValueError),
    ],
)
def test_evaluate_validates_seeds(seeds, error):
    env = make_env("quadruple")
    try:
        with pytest.raises(error):
            evaluate(env=env, policies={"policy": "hold"}, seeds=seeds, max_steps=1)
    finally:
        env.close()


def test_evaluate_validates_the_public_policy_boundary():
    class IncompletePolicy:
        def metadata(self):
            return {"id": "incomplete"}

    class InvalidMetadataPolicy:
        def reset(self, seed=None):
            del seed

        def act(self, observation, context):
            del context
            return np.zeros_like(observation[:2])

        def metadata(self):
            return []

    env = make_env("quadruple")
    try:
        for policies in ({}, [], "pid"):
            with pytest.raises(ValueError, match="non-empty mapping"):
                evaluate(env=env, policies=policies, seeds=[0])
        with pytest.raises(ValueError, match="policy labels"):
            evaluate(env=env, policies={"": "pid"}, seeds=[0])
        with pytest.raises(TypeError, match="policy must provide"):
            evaluate(
                env=env,
                policies={"policy": IncompletePolicy()},
                seeds=[0],
                max_steps=1,
            )
        with pytest.raises(TypeError, match="metadata.*mapping"):
            evaluate(
                env=env,
                policies={"policy": InvalidMetadataPolicy()},
                seeds=[0],
                max_steps=1,
            )
    finally:
        env.close()


def test_compare_matches_individual_evaluation_and_return_ordering(tmp_path):
    env = make_env("quadruple")
    try:
        pid = make_controller("pid", env=env)
        single = evaluate(env=env, policies={"policy": pid}, seeds=(3, 4), max_steps=3)["evaluations"]["policy"]
        comparison = evaluate(
            env=env,
            policies={"pid": pid, "hold": "hold"},
            seeds=(3, 4),
            max_steps=3,
            output=tmp_path / "comparison",
        )
    finally:
        env.close()
    assert comparison["seeds"] == [3, 4]
    assert comparison["evaluations"]["pid"] == single
    report = json.loads((tmp_path / "comparison/comparison.json").read_text())
    assert "trajectory" not in report["evaluations"]["pid"]["episodes"][1]
    archive = report["trajectory_archive"]
    archived_seed_4 = next(
        entry
        for entry in archive["entries"]
        if entry["policy"] == "pid" and entry["seed"] == 4
    )
    with np.load(tmp_path / "comparison" / archive["file"], allow_pickle=False) as data:
        prefix = archived_seed_4["id"]
        np.testing.assert_allclose(
            data[f"{prefix}__true_state"],
            single["episodes"][1]["trajectory"]["true_state"],
        )
        np.testing.assert_allclose(
            data[f"{prefix}__reward"],
            single["episodes"][1]["trajectory"]["reward"],
        )
    means = {
        label: result["aggregate"]["return"]["mean"]
        for label, result in comparison["evaluations"].items()
    }
    assert comparison["ordering"] == sorted(
        means, key=lambda label: (-means[label], label)
    )


@pytest.mark.parametrize("scenario", ("quadruple", "three_tank"))
def test_compare_reuses_identical_cases_for_every_policy(tmp_path, scenario):
    env = make_env(scenario, benchmark="tracking")
    try:
        comparison = evaluate(
            env=env,
            policies={"pid": "pid", "mpc": "mpc"},
            seeds=(0, 1, 2),
            max_steps=1,
            output=tmp_path / scenario,
        )
    finally:
        env.close()

    pid_episodes = comparison["evaluations"]["pid"]["episodes"]
    mpc_episodes = comparison["evaluations"]["mpc"]["episodes"]
    pid_specs = [episode["episode_spec"] for episode in pid_episodes]
    assert pid_specs == [episode["episode_spec"] for episode in mpc_episodes]
    assert len({repr(spec) for spec in pid_specs}) == 3
    assert [
        episode["episode_parameters"]["case_seed"]
        for episode in pid_episodes
    ] == [0, 1, 2]


def test_compare_allows_constraint_names_observed_by_only_one_policy(tmp_path):
    env = make_env("quadruple", benchmark="tracking")
    try:
        unsafe_pid = make_controller(
            "pid",
            env=env,
            config={
                "matrix_terms": [
                    {
                        "actuator": "pump_1_voltage",
                        "output": "lower_tank_1_level",
                        "kp": 0.0,
                        "ki": 0.0,
                        "kd": 0.0,
                    },
                    {
                        "actuator": "pump_2_voltage",
                        "output": "lower_tank_2_level",
                        "kp": 0.0,
                        "ki": 0.0,
                        "kd": 0.0,
                    },
                ],
                "bias": [1.0, 1.0],
            },
        )
        comparison = evaluate(
            env=env,
            policies={"unsafe": unsafe_pid, "safe": "mpc"},
            seeds=(0,),
            output=tmp_path / "comparison",
        )
    finally:
        env.close()

    assert comparison["evaluations"]["unsafe"]["episodes"][0]["terminated"]
    assert not comparison["evaluations"]["safe"]["episodes"][0]["terminated"]
    assert comparison["ordering"][0] == "safe"
    assert comparison["trajectory_schema"]["constraint_cost_names"] == [
        "tank_overflow_limit"
    ]


def test_compare_does_not_hide_one_unsafe_case_behind_a_zero_median(tmp_path):
    env = make_env("quadruple", benchmark="tracking")
    try:
        unsafe = make_controller(
            "pid",
            env=env,
            config={
                "matrix_terms": [
                    {
                        "actuator": actuator,
                        "output": output,
                        "kp": 0.0,
                        "ki": 0.0,
                        "kd": 0.0,
                    }
                    for actuator, output in (
                        ("pump_1_voltage", "lower_tank_1_level"),
                        ("pump_2_voltage", "lower_tank_2_level"),
                    )
                ],
                "bias": [1.0, 1.0],
            },
        )
        fallback = make_controller("mpc", env=env)

        class OneCaseUnsafePolicy:
            def __init__(self):
                self.env = env

            def reset(self, seed=None):
                unsafe.reset(seed)
                fallback.reset(seed)

            def act(self, observation, context):
                policy = (
                    unsafe
                    if env.unwrapped.episode_parameters["case_seed"] == 0
                    else fallback
                )
                return policy.act(observation, context)

            def metadata(self):
                return {"id": "one-case-unsafe"}

        comparison = evaluate(
            env=env,
            policies={
                "a-one-case-unsafe": OneCaseUnsafePolicy(),
                "z-all-safe": make_controller("mpc", env=env),
            },
            seeds=(0, 1, 2),
            output=tmp_path / "comparison",
        )
    finally:
        env.close()

    unsafe_rate = comparison["evaluations"]["a-one-case-unsafe"]["aggregate"][
        "unsafe_rate"
    ]
    assert unsafe_rate["median"] == 0.0
    assert unsafe_rate["mean"] > 0.0
    assert comparison["evaluations"]["z-all-safe"]["aggregate"]["unsafe_rate"][
        "mean"
    ] == 0.0
    assert comparison["ordering"][0] == "z-all-safe"


def test_quadruple_pid_safely_completes_tracking_benchmark():
    env = make_env("quadruple", benchmark="tracking")
    try:
        result = evaluate(env=env, policies={"policy": "pid"}, seeds=(0, 1, 2))["evaluations"]["policy"]
    finally:
        env.close()

    assert all(not episode["terminated"] for episode in result["episodes"])
    assert result["aggregate"]["episode_length"]["mean"] == 180.0
    assert result["aggregate"]["tracking_iae"]["mean"] < 20.0


def test_compare_uses_reward_direction_and_writes_json_and_svg(tmp_path):
    output = tmp_path / "comparison"
    env = make_env("three_tank")
    try:
        result = evaluate(
            env=env,
            policies={"pid": "pid", "hold": "hold"},
            seeds=(0, 1),
            max_steps=2,
            output=output,
        )
    finally:
        env.close()
    means = {
        label: evaluation["aggregate"]["return"]["mean"]
        for label, evaluation in result["evaluations"].items()
    }
    assert result["ranking_metrics"] == [
        {"name": "return", "direction": "maximize", "aggregate": "mean"}
    ]
    assert result["schema_version"] == "aiogym.evaluation.v7"
    report = json.loads((output / "comparison.json").read_text())
    assert report["schema_version"] == "aiogym.comparison.v7"
    assert result["trajectory_seed"] == 0
    assert report["trajectory_archive"]["schema_version"] == (
        "aiogym.trajectory-archive.v1"
    )
    assert report["trajectory_archive"]["file"] == "trajectories.npz"
    assert len(report["trajectory_archive"]["entries"]) == 4
    assert result["ordering"] == sorted(
        means, key=lambda label: (-means[label], label)
    )
    assert report["ordering"] == result["ordering"]
    svg_path = output / "comparison.svg"
    svg = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(svg)
    text = " ".join(root.itertext())
    assert "Absolute performance" in text
    assert "Paired tracking cost vs PID" in text
    assert "N/A — no comparable pairs" in text
    assert "trajectory seed: 0; evaluation cases: 2; baseline: pid" in text
    assert sorted(path.name for path in output.iterdir()) == [
        "comparison.json",
        "comparison.svg",
        "trajectories.npz",
    ]

    env = make_env("three_tank")
    try:
        with pytest.raises(FileExistsError, match="non-empty directory"):
            evaluate(
                env=env,
                policies={"pid": "pid", "hold": "hold"},
                seeds=(0,),
                max_steps=1,
                output=output,
            )
    finally:
        env.close()


def test_compare_plots_changing_disturbance_data():
    report = _plot_report("three_tank", benchmark="disturbance-rejection")
    for evaluation in report["evaluations"].values():
        evaluation["episodes"][0]["trajectory"]["disturbance"][-1]["bv12_open"] = 1
    figure = _comparison_figure(report)
    axis = next(axis for axis in figure.axes if axis.get_title(loc="left") == "Disturbance: bv12_open")
    assert axis.get_ylim() == (0, 1)
    assert axis.lines[0].get_ydata().tolist() == [0, 1]


def test_extraction_plot_uses_model_time_and_control_success():
    result = _plot_report("extraction", benchmark="tracking")
    # Synthetic complete cases straddle the final 10-control-step threshold.
    for label, hold_steps in (("pid", 10), ("hold", 9)):
        case = result["evaluations"][label]["episodes"][0]
        case.update(length=100, terminated=False, truncated=True)
        case["episode_spec"]["horizon"] = 100
        case["metrics"].update(
            safe_completion=1.0, control_success=float(hold_steps == 10),
            constraint_violations=0,
            settling_time=100 * result["environment"]["control_dt"] - hold_steps * result["environment"]["control_dt"],
        )
    assert result["trajectory_schema"]["time_unit"] == "h"
    figure = _comparison_figure(result)
    axes = [axis for axis in figure.axes if axis.get_xlabel().startswith("time")]
    assert all(axis.get_xlabel() == "time [h]" for axis in axes)
    table = next(iter(next(axis for axis in figure.axes if axis.get_gid() == "summary").tables))
    assert table[2, 1].get_text().get_text() == "100% (1/1)"
    assert table[2, 2].get_text().get_text() == "0% (0/1)"
    np.testing.assert_allclose(axes[0].lines[0].get_xdata(),
                               result["evaluations"]["pid"]["episodes"][0]["trajectory"]["physical_time"])


def test_evaluate_uses_benchmark_ranking_without_implicit_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with make_env("quadruple", benchmark="disturbance-rejection") as env:
        result = evaluate(env=env, policies={"pid": "pid", "hold": "hold"},
                          seeds=(0, 1), max_steps=2)
    assert result["ranking_metrics"] == [
        {"name": "unsafe_rate", "direction": "minimize", "aggregate": "mean"},
        {"name": "return", "direction": "maximize", "aggregate": "mean"},
    ]
    assert "return" in result["evaluations"]["pid"]["aggregate"]
    assert all("trajectory" in episode for evaluation in result["evaluations"].values()
               for episode in evaluation["episodes"])
    assert list(tmp_path.iterdir()) == []


def test_evaluate_without_output_does_not_touch_old_benchmark_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "runs/three-tank/benchmarks/tracking"
    output.mkdir(parents=True)
    (output / "comparison.json").write_text("previous report")
    (output / "notes.txt").write_text("keep")
    original = {p.name: p.read_bytes() for p in output.iterdir()}
    with make_env("three_tank", benchmark="tracking") as env:
        evaluate(env=env, policies={"pid": "pid"}, seeds=(0,), max_steps=1)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == original


def test_compare_mean_ranking_and_paired_scores_use_matching_cases(tmp_path, monkeypatch):
    module = importlib.import_module("aiogym.workflows.evaluate")
    env = make_env("quadruple", benchmark="tracking")
    try:
        template = evaluate(env=env, policies={"policy": "pid"}, seeds=(0, 1, 2), max_steps=2)["evaluations"]["policy"]
        batches = {}
        for label, returns in (("candidate", [-4, -4, -4]), ("reference", [-1, -1, -50])):
            batch = copy.deepcopy(template)
            batch["policy"] = {"id": "pid" if label == "reference" else "custom"}
            for episode, value in zip(batch["episodes"], returns):
                episode.update({"return": value, "truncated": True})
                episode["episode_spec"]["horizon"] = 2
                episode["metrics"].update({"return": value, "tracking_ise": -2 * value, "safe_completion": 1.0})
            for key in ("return", "episode_return"):
                batch["aggregate"][key].update(mean=float(np.mean(returns)), median=float(np.median(returns)))
            batch["return_distribution"] = returns
            batches[label] = batch
        monkeypatch.setattr(module, "_evaluate", lambda **kwargs: batches[kwargs["policy"]])
        result = evaluate(
            env=env, policies={"candidate": "candidate", "reference": "reference"},
            seeds=(0, 1, 2), output=tmp_path / "paired",
        )
        assert result["ordering"] == ["candidate", "reference"]
        assert batches["candidate"]["aggregate"]["return"]["median"] < batches["reference"]["aggregate"]["return"]["median"]
        figure = _comparison_figure(result)
        axis = next(axis for axis in figure.axes if axis.get_gid() == "paired-cost")
        median = next(line for line in axis.lines if line.get_gid() == "median-candidate")
        assert median.get_xdata().tolist() == pytest.approx([4, 4])
        batches["reference"]["episodes"][0]["episode_spec"]["reference"][0] += 1
        with pytest.raises(ValueError, match="identical physical cases"):
            evaluate(
                env=env, policies={"candidate": "candidate", "reference": "reference"},
                seeds=(0, 1, 2), output=tmp_path / "different-cases",
            )
    finally:
        env.close()


def test_paired_plot_marks_zero_costs_and_noncomparable_cases():
    report = _plot_report("quadruple", seeds=range(7))
    for label, evaluation in report["evaluations"].items():
        for episode in evaluation["episodes"]:
            episode["episode_spec"]["horizon"] = 2
            episode["truncated"] = True
            episode["metrics"]["safe_completion"] = 1.0
            episode["metrics"]["tracking_ise"] = 1 if label == "pid" else 0
    pid, hold = (report["evaluations"][label]["episodes"] for label in ("pid", "hold"))
    pid[0]["metrics"]["tracking_ise"] = 0
    pid[1]["metrics"]["tracking_ise"] = 1e-8
    hold[1]["metrics"]["tracking_ise"] = 1
    hold[2]["metrics"]["constraint_violations"] = 1
    hold[3]["terminated"] = True
    hold[4]["truncated"] = False
    pid[5]["terminated"] = True
    for episode in [*hold[2:5], pid[5]]:
        episode["metrics"]["safe_completion"] = 0.0
    figure = _comparison_figure(report)
    axis = next(axis for axis in figure.axes if axis.get_gid() == "paired-cost")
    assert axis.get_yticklabels()[0].get_text() == "hold (2/7 valid pairs)"
    median = next(line for line in axis.lines if line.get_gid() == "median-hold")
    assert median.get_xdata().tolist() == pytest.approx([5e7, 5e7])


def test_evaluate_multiple_policies_without_benchmark_or_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with make_env("quadruple") as env:
        result = evaluate(env=env, policies={"pid": "pid", "hold": "hold"},
                          seeds=(0,), max_steps=1)
    assert set(result["evaluations"]) == {"pid", "hold"}
    assert list(tmp_path.iterdir()) == []


def test_batch_comparison_reports_endpoint_quality_and_task_success(tmp_path):
    env = make_env("crystallization", benchmark="tracking")
    try:
        result = evaluate(env=env, policies={"pid": "pid", "hold": "hold"},
                                  seeds=(0,), output=tmp_path / "batch")
        assert [row["name"] for row in result["ranking_metrics"]] == [
            "safe_completion", "control_success", "terminal_quality_cost",
        ]
        assert result["ranking_metrics"][1]["aggregate"] == "mean"
        assert "settling_fraction" not in result
        svg = (tmp_path / "batch/comparison.svg").read_text()
        root = ET.fromstring(svg)
        assert "Paired terminal quality cost vs PID" in " ".join(root.itertext())
        assert "Endpoint coefficient of variation error [dimensionless] (median)" in " ".join(root.itertext())
        assert "Endpoint mean crystal size error [um] (median)" in " ".join(root.itertext())
        assert "Relative ISE" not in svg and "last 10%" not in svg
        for evaluation in result["evaluations"].values():
            metrics = evaluation["episodes"][0]["metrics"]
            assert "settling_time" not in metrics and "tracking_ise" not in metrics
            assert metrics["safe_completion"] == 1
    finally:
        env.close()


def test_extraction_energy_integrates_native_hours():
    env = make_env("extraction")
    try:
        result = evaluate(env=env, policies={"policy": "hold"}, seeds=(0,), max_steps=2)["evaluations"]["policy"]
        case = result["episodes"][0]
        expected = sum(
            env.unwrapped.model.energy_kw(np.asarray(action)) * env.unwrapped.control_dt
            for action in case["trajectory"]["applied_action"]
        )
        assert case["metrics"]["energy"] == pytest.approx(expected)
    finally:
        env.close()


@pytest.mark.parametrize("failure", ["render", "commit"])
def test_evaluation_export_publishes_all_files_or_none(tmp_path, monkeypatch, failure):
    module = importlib.import_module("aiogym.workflows._evaluation_report")
    output = tmp_path / "evaluation"
    (tmp_path / "notes.txt").write_text("keep")

    replace = module.os.replace

    def fail(*args):
        if failure == "commit" and args[1] != output:
            return replace(*args)
        raise OSError("injected export failure")

    if failure == "render":
        monkeypatch.setattr(module, "render_trajectory_svg", fail)
    else:
        monkeypatch.setattr(module.os, "replace", fail)
    with make_env("heater") as env:
        with pytest.raises(OSError, match="injected export failure"):
            evaluate(env=env, policies={"pid": "pid"}, seeds=(1,), max_steps=2, output=output)
    assert list(output.iterdir()) == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["evaluation", "notes.txt"]
    assert (tmp_path / "notes.txt").read_text() == "keep"


def test_training_validation_matches_metrics_without_building_trajectory_reports(monkeypatch):
    module = importlib.import_module("aiogym.workflows.evaluate")
    env = make_env("heater", randomize=True)
    try:
        full = evaluate(env=env, policies={"policy": "hold"}, seeds=[0, 1], max_steps=3)["evaluations"]["policy"]
        def unexpected_report(*args, **kwargs):
            raise AssertionError("training validation must not build trajectory reports")
        monkeypatch.setattr(module, "_trajectory", unexpected_report)
        compact = module._evaluate(
            env=env, policy="hold", seeds=[0, 1], max_steps=3, include_trajectories=False,
        )
        assert compact["aggregate"] == full["aggregate"]
        assert compact["episodes"] == [
            {key: value for key, value in row.items() if key != "trajectory"}
            for row in full["episodes"]
        ]
        assert _validation_summary(compact["episodes"]) == _validation_summary(full["episodes"])
    finally:
        env.close()


@pytest.fixture
def curve():
    return {
        "schema_version": "aiogym.training_curve.v2",
        "record_every": 20_000,
        "initial_steps": 0,
        "actual_steps": 20_000,
        "records": [{
            "start_step": 0, "end_step": 20_000, "transition_count": 20_000,
            "mean_reward": -999, "reward_std": 0,
            "minimum_reward": -999, "maximum_reward": -999,
            "completed_episodes": 0, "terminated_episodes": 0,
            "truncated_episodes": 0,
        }],
        "episodes": [],
    }


@pytest.fixture
def history():
    seeds = [1000, 1001, 1002, 1003]
    records = []
    for step, returns in ((0, [-100, -200, -300, -400]),
                          (10_000, [-2, -4, -8, -16]),
                          (20_000, [-1, -2, -6, -9])):
        episodes = [{
            "seed": seed, "return": value, "length": 225,
            "terminated": False, "truncated": True,
            "episode_spec": {"horizon": 225, "reference": [seed / 1000]},
            "runtime_variation": {},
            "metrics": {"safe_completion": 1.0, "control_success": 0.0},
        } for seed, value in zip(seeds, returns)]
        records.append({"step": step, "episodes": episodes})
    last = records[-1]["episodes"]
    last[0]["metrics"]["control_success"] = 1.0
    for episode in last[2:]:
        episode["metrics"]["safe_completion"] = 0.0
    return {"schema_version": "aiogym.training_evaluation.v5",
            "success_criterion": "Safe full episode and successful regulation.",
            "seeds": seeds, "records": records, "best_step": 10_000}


def _plot(tmp_path, curve, history, **kwargs):
    path = plot_training_curve(
        curve, evaluation_history=history,
        output=tmp_path / "curve.svg", **kwargs,
    )
    ET.parse(path)
    return _training_figure(curve, history, _validation_rows(history, curve))


def test_fixed_validation_mean_p10_and_success_use_all_cases(tmp_path, curve, history):
    root = _plot(tmp_path, curve, history)
    assert root.axes[0].lines[0].get_ydata().tolist() == [-250, -7.5, -4.5]
    assert root.axes[0].lines[1].get_ydata().tolist() == pytest.approx([
        np.quantile([e["return"] for e in row["episodes"]], 0.1)
        for row in history["records"]
    ])
    assert root.axes[1].lines[0].get_ydata().tolist() == [100, 100, 50]
    assert root.axes[1].lines[1].get_ydata().tolist() == [0, 0, 25]
    text = " ".join(t.get_text() for t in root.texts)
    assert "successful regulation" in text
    assert "selected best: 10,000 steps" in text
    assert "-999" not in text


def test_current_history_uses_task_metrics_without_settling_time(tmp_path, curve, history):
    history.update(schema_version="aiogym.training_evaluation.v5",
                   success_criterion="Safe full batch; endpoint quality within tolerance.")
    for record in history["records"]:
        for episode in record["episodes"]:
            episode.update(terminated=True, truncated=False, length=225)
            episode["episode_spec"]["terminal_at_horizon"] = True
            episode["metrics"] = {"safe_completion": 1.0, "control_success": 1.0}
    root = _plot(tmp_path, curve, history)
    assert root.axes[1].lines[1].get_ydata().tolist() == [100, 100, 100]
    text = " ".join(t.get_text() for t in root.texts)
    assert "endpoint quality within tolerance" in text
    assert "last 10%" not in text


def test_without_validation_does_not_plot_training_rewards(tmp_path, curve):
    path = plot_training_curve(curve, output=tmp_path / "empty.svg")
    root = ET.parse(path).getroot()
    assert "No validation data" in " ".join(root.itertext())
    assert "-999" not in " ".join(root.itertext())


def test_plot_does_not_require_training_windows_but_resume_validates_them(tmp_path, curve, history):
    curve["records"][0]["transition_count"] -= 1
    with pytest.raises(ValueError, match="contiguous step windows"):
        _validate_curve(curve)
    _plot(tmp_path, {key: curve[key] for key in ("initial_steps", "actual_steps")}, history)


@pytest.mark.parametrize("invalid, message", [
    ({"length": 226}, "length exceeds its horizon"),
    ({"terminated": "false"}, "terminated must be bool"),
])
def test_plot_ignores_execution_fields_checked_on_resume(tmp_path, curve, history, invalid, message):
    history["records"][0]["episodes"][0].update(invalid)
    with make_env("heater", randomize=True) as env:
        history["environment"] = environment_metadata(env)
        training = {"completed_steps": curve["actual_steps"], "history": {
            "curve": curve, "evaluation": history, "best_checkpoint": None,
        }}
        with pytest.raises((ValueError, TypeError), match=message):
            _resume_history(tmp_path / "model.zip", training, evaluation_env=env)
    for record in history["records"]:
        for episode in record["episodes"]:
            for field in ("length", "terminated", "truncated"):
                del episode[field]
    _plot(tmp_path, curve, history)


@pytest.mark.parametrize("change, message", [
    (lambda h: h["records"][1]["episodes"].pop(), "same ordered seeds"),
    (lambda h: h["records"][1]["episodes"][0]["episode_spec"].update(reference=[99]), "remain fixed"),
    (lambda h: h["records"][1]["episodes"][0].update(runtime_variation={"noise": 1}), "remain fixed"),
    (lambda h: h["records"][1].update(step=0), "steps must increase"),
    (lambda h: h.update(best_step=123), "best_step"),
    (lambda h: h["records"].pop(), "initial and final"),
    (lambda h: h["records"][0]["episodes"][0]["metrics"].pop("control_success"), "control_success"),
])
def test_invalid_validation_inputs_do_not_create_artifacts(tmp_path, curve, history, change, message):
    history = copy.deepcopy(history)
    change(history)
    with pytest.raises((ValueError, TypeError), match=message):
        _plot(tmp_path, curve, history)
    assert not (tmp_path / "curve.svg").exists()


def test_replot_refuses_to_overwrite_existing_output(tmp_path, curve, history):
    _plot(tmp_path, curve, history)
    with pytest.raises(FileExistsError):
        _plot(tmp_path, curve, history)


def test_curve_json_and_continuation_keep_step_values(tmp_path, curve, history):
    curve["initial_steps"] = 10_000
    curve["records"][0].update(start_step=10_000, transition_count=10_000)
    history["records"] = history["records"][1:]
    curve_path, history_path = tmp_path / "curve.json", tmp_path / "history.json"
    curve_path.write_text(json.dumps(curve))
    history_path.write_text(json.dumps(history))
    path = plot_training_curve(curve_path, evaluation_history=history_path,
                               output=tmp_path / "curve.svg")
    ET.parse(path)
    figure = _training_figure(curve, history, _validation_rows(history, curve))
    assert figure.axes[0].get_xlim() == (10_000, 20_000)
    np.testing.assert_array_equal(figure.axes[0].lines[0].get_xdata(), [10_000, 20_000])
