from __future__ import annotations

import copy
import subprocess
import sys

import gymnasium as gym
import numpy as np
import pytest

import aiogym
from aiogym import make_env
from aiogym.rl.sb3 import SB3CheckpointPolicy
from aiogym.workflows._metadata import (
    environment_metadata,
    validate_environment_compatibility,
)


def test_sb3_adapter_uses_predict_without_importing_sb3_at_module_import():
    code = (
        "import sys; import aiogym.rl.sb3; "
        "assert 'stable_baselines3' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

    class FakeModel:
        def predict(self, observation, deterministic=True):
            assert deterministic
            return np.asarray([0.25, 0.75], dtype=np.float32), None

    policy = SB3CheckpointPolicy(FakeModel(), algorithm="sac", checkpoint="fake.zip")
    action = policy.act(np.zeros(3), {})
    assert action.tolist() == pytest.approx([0.25, 0.75])
    assert policy.metadata()["algorithm"] == "sac"


def test_load_policy_rejects_non_aiogym_checkpoint(tmp_path):
    checkpoint = tmp_path / "model.zip"
    checkpoint.write_bytes(b"not a checkpoint")
    env = aiogym.make_env("quadruple")
    try:
        with pytest.raises(ValueError, match="valid AIO-Gym"):
            aiogym.load_policy(checkpoint, env=env)
    finally:
        env.close()


def test_function_policy_resets_and_records_checked_declaration(tmp_path):
    with aiogym.make_env("heater", randomize=True) as env:
        resets, contexts = [], []
        state = {"step": 0}
        metadata = {
            "id": "external_stateful",
            "environment": aiogym.environment_metadata(env),
            "information_access": ["observation", "context"],
        }

        def reset(*, seed):
            resets.append(seed)
            state["step"] = 0

        def act(observation, context):
            contexts.append(context)
            state["step"] += 1
            return np.full(env.action_space.shape, 0.4 + 0.01 * state["step"])

        policy = aiogym.FunctionPolicy(act, reset=reset, metadata=metadata)
        metadata["environment"]["scenario"] = "modified_after_construction"
        assert isinstance(policy, aiogym.Policy)
        report = aiogym.evaluate(
            env=env, policies={"external": policy, "hold": "hold"},
            seeds=[7, 8], max_steps=2, output=tmp_path / "comparison",
        )
        result = report["evaluations"]["external"]
        assert resets == [7, 8]
        assert [row["step_index"] for row in contexts] == [0, 1, 0, 1]
        assert set(contexts[0]) == {"step_index", "physical_time", "reference"}
        assert result["policy"]["declared_environment_check"] == "matched"
        assert result["policy"]["information_access"] == ["observation", "context"]
        assert result["episodes"][0]["trajectory"]["commanded_action"][0] == pytest.approx([0.41, 0.41])
        assert "step-limited: max_steps=2" in (tmp_path / "comparison/comparison.svg").read_text()
        collected = aiogym.collect(
            env=env, policy=policy, episodes=1, max_steps=1, output=tmp_path / "dataset",
        )
        assert collected["metadata"]["policy"]["declared_environment_check"] == "matched"


def test_external_declaration_mismatch_fails_before_rollout_or_dataset(tmp_path, monkeypatch):
    with aiogym.make_env("heater") as env:
        expected = aiogym.environment_metadata(env)
        expected["policy_interface"]["action"].reverse()
        policy = aiogym.FunctionPolicy(
            lambda observation, context: [0.4, 0.7], metadata={"environment": expected},
        )

        def unexpected_reset(**kwargs):
            raise AssertionError("incompatible policy reached reset")

        monkeypatch.setattr(env, "reset", unexpected_reset)
        with pytest.raises(ValueError, match="policy policy_interface is incompatible"):
            aiogym.evaluate(env=env, policies={"policy": policy}, seeds=[0], max_steps=1)
        with pytest.raises(ValueError, match="policy policy_interface is incompatible"):
            aiogym.collect(env=env, policy=policy, output=tmp_path / "dataset")
        assert not (tmp_path / "dataset").exists()


def test_function_policy_without_declaration_does_not_claim_compatibility_or_clip():
    with aiogym.make_env("heater") as env:
        policy = aiogym.FunctionPolicy(lambda observation, context: [0.4, 0.7])
        result = aiogym.evaluate(env=env, policies={"policy": policy}, seeds=[0], max_steps=1)["evaluations"]["policy"]
        assert result["policy"]["declared_environment_check"] == "not_provided"
        invalid = aiogym.FunctionPolicy(lambda observation, context: [2.0, 0.7])
        with pytest.raises(ValueError, match="policy output must belong directly"):
            aiogym.evaluate(env=env, policies={"policy": invalid}, seeds=[0], max_steps=1)


def test_observation_function_works_in_all_public_policy_workflows(tmp_path):
    observations = []

    def act(observation):
        observations.append(observation.copy())
        return [0.4, 0.75]

    with aiogym.make_env("heater", benchmark="tracking") as env:
        evaluation = aiogym.evaluate(env=env, policies={"policy": act}, seeds=[0], max_steps=2)["evaluations"]["policy"]
        comparison = aiogym.evaluate(
            env=env, policies={"mine": act, "hold": "hold"}, seeds=[0],
            max_steps=2, output=tmp_path / "comparison",
        )
        collected = aiogym.collect(
            env=env, policy=act, episodes=1, seed=0,
            max_steps=2, output=tmp_path / "dataset",
        )
    assert len(observations) == 6
    assert all(row.shape == (5,) for row in observations)
    assert evaluation["policy"]["declared_environment_check"] == "not_provided"
    assert comparison["evaluations"]["mine"]["aggregate"] == evaluation["aggregate"]
    episode = aiogym.DatasetReader(collected["path"]).load_episode(0)
    np.testing.assert_allclose(episode.array("action"), [[0.4, 0.75]] * 2)


def test_equal_shapes_do_not_imply_equal_channel_semantics():
    env = make_env("heater")
    try:
        metadata = environment_metadata(env)
        validate_environment_compatibility(metadata, env)
        reordered = copy.deepcopy(metadata)
        reordered["policy_interface"]["observation"].reverse()
        changed_unit = copy.deepcopy(metadata)
        changed_unit["policy_interface"]["action"][0]["unit"] = "different-unit"
        changed_version = copy.deepcopy(metadata)
        changed_version["policy_interface"]["version"] += 1
        for incompatible in (reordered, changed_unit, changed_version):
            with pytest.raises(ValueError, match="policy_interface is incompatible"):
                validate_environment_compatibility(incompatible, env)
    finally:
        env.close()


def test_wrapper_must_declare_its_actual_interface():
    env = make_env("heater")
    try:
        with pytest.raises(TypeError, match="explicitly implement policy_interface"):
            environment_metadata(gym.Wrapper(env))

        class WrongBounds(gym.Wrapper):
            def policy_interface(self):
                interface = self.env.policy_interface()
                interface["action"][0]["high"] = 0.5
                return interface

        with pytest.raises(ValueError, match="action high does not match space"):
            environment_metadata(WrongBounds(env))
    finally:
        env.close()
