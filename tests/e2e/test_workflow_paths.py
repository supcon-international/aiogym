from __future__ import annotations

import numpy as np
import pytest

import aiogym
from experiments.cascade.scenario import SCENARIO as CASCADE


pytest.importorskip("stable_baselines3")

pytestmark = [pytest.mark.rl, pytest.mark.e2e]

SMALL_POLICY = {"policy_kwargs": {"net_arch": [8, 8]}}


@pytest.mark.parametrize(
    ("scenario", "reward"),
    [
        (CASCADE, "regulation"),
        ("crystallization", "batch-quality"),
        ("cstr", "regulation"),
        ("extraction", "regulation"),
        ("heater", "regulation"),
        ("hvac", "regulation"),
        ("quadruple", "regulation"),
        ("three_tank", "regulation"),
    ],
)
def test_data_train_load_evaluate_and_compare_pipeline(
    tmp_path,
    scenario,
    reward,
):
    env = aiogym.make_env(scenario, reward=reward)
    scenario_id = env.unwrapped.scenario.id
    try:
        pid = aiogym.make_controller("pid", env=env)
        mpc = aiogym.make_controller("mpc", env=env)
        collected = aiogym.collect(
            env=env,
            policy=pid,
            episodes=1,
            seed=3,
            max_steps=2,
            output=tmp_path / scenario_id / "dataset",
        )
        trained = aiogym.train(
            env=env,
            evaluate_every=None,
            algorithm="sac",
            steps=2,
            seed=4,
            algorithm_kwargs=SMALL_POLICY,
            dataset=collected["path"],
            behavior_cloning_epochs=1,
            behavior_cloning_batch_size=2,
            output=tmp_path / scenario_id / "train",
        )
        learned = aiogym.load_policy(
            trained["checkpoint"],
            env=env,
        )
        single = aiogym.evaluate(
            env=env,
            policies={"policy": learned},
            seeds=(7, 8),
            max_steps=2,
        )["evaluations"]["policy"]
        comparison = aiogym.evaluate(
            env=env,
            policies={"pid": pid, "mpc": mpc, "sac": learned},
            seeds=(7, 8),
            max_steps=2,
            output=tmp_path / scenario_id / "comparison",
        )
    finally:
        env.close()

    dataset = aiogym.DatasetReader(collected["path"])
    assert len(dataset) == 1
    assert dataset.transition_count == 2
    assert trained["behavior_cloning_artifact"].endswith(
        "behavior_cloning.json"
    )
    assert single["seeds"] == [7, 8]
    assert comparison["seeds"] == [7, 8]
    assert comparison["evaluations"]["sac"]["aggregate"] == single["aggregate"]
    assert (
        tmp_path / scenario_id / "comparison" / "trajectories.npz"
    ).is_file()
    assert set(comparison["ordering"]) == {"pid", "mpc", "sac"}
    assert np.isfinite(
        comparison["evaluations"]["pid"]["aggregate"]["episode_return"][
            "mean"
        ]
    )
