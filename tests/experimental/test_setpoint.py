from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

import aiogym
from aiogym.core.rollout import rollout
from experiments.cascade.scenario.model import CascadeModel
from aiogym.workflows._metadata import environment_metadata


def test_setpoint_replays_decision_case_and_preserves_channel_settings():
    delay = {"action_steps": 1, "observation_steps": 2}
    with aiogym.make_env("experimental/cascade", control="setpoint", delay=delay) as env:
        base = env.unwrapped
        case = base.default_episode
        state = list(case.initial_state)
        state[base.model.integral.start] += .01
        action = np.asarray(case.initial_action, dtype=np.float32)
        action[0] += .1
        case = replace(case, initial_state=state, initial_action=action, horizon=2,
                       disturbance_schedule={1: {"ambient_temperature": 24.0}})
        _, initial = env.reset(seed=3, options={"episode": case})
        np.testing.assert_array_equal(base.state, state)
        np.testing.assert_array_equal(initial["previous_applied_action"], action)
        assert initial["episode_spec"] == case.as_dict()
        assert initial["runtime_variation"]["action_delay_steps"] == 1
        assert initial["runtime_variation"]["observation_delay_steps"] == 2
        _, _, _, truncated, info = env.step(action)
        assert not truncated and info["physical_time"] == 10
        assert info["disturbance"]["ambient_temperature"] == 24.0
        assert info["runtime_variation"] == initial["runtime_variation"]
        _, _, _, truncated, info = env.step(action)
        assert truncated and info["physical_time"] == 20


def test_setpoint_case_with_substep_event_and_partial_last_decision_is_reproducible():
    with aiogym.make_env("experimental/cascade", control="setpoint") as env:
        plant = env.plant_env.unwrapped
        native = replace(plant.default_episode, horizon=6,
                         disturbance_schedule={2: {"ambient_temperature": 24.0}})
        policy = aiogym.make_controller("hold", env=env)
        env.reset(options={"episode": native})
        state = list(env.episode.initial_state)
        state[env.model.integral.start] += 0.01
        opening = np.asarray(env.episode.initial_action)
        opening[0] += 0.1
        case = replace(env.episode, initial_state=state, initial_action=opening)
        original = rollout(env, policy, reset_options={"episode": case})
        record = json.loads(json.dumps(original.reset_info["episode_spec"]))
        assert record["pid_episode"] == native.as_dict()
        replay = rollout(env, policy, reset_options={"episode": record})
        assert replay.reset_info["episode_spec"] == record
        np.testing.assert_array_equal(replay.reset_info["true_state"], state)
        np.testing.assert_allclose(replay.reset_info["previous_applied_action"], opening)
        assert [t.physical_time for t in replay.transitions] == [10, 12]
        for before, after in zip(original.transitions, replay.transitions, strict=True):
            np.testing.assert_array_equal(before.next_observation, after.next_observation)
            assert before.reward == after.reward
        first, last = replay.transitions
        assert last.truncated and len(last.info["pid_samples"]) == 1
        last_kw = plant.model.action_energy_kw(last.info["applied_actuator_action"],
                                               plant.state, last.info["transition_disturbance"])
        assert last.info["energy_kw"] == pytest.approx(last_kw)
        metrics = env.reward.episode_metric_function(env, replay)
        assert metrics["energy"] == pytest.approx((first.info["energy_kw"] * 10 + last_kw * 2) / 3600)


def test_setpoint_prediction_matches_execution_and_preserves_pi_memory():
    with aiogym.make_env(
        "experimental/cascade", control="setpoint", parameters={"heater": [1, 1, 1]}
    ) as env:
        observation, info = env.reset(seed=4)
        assert observation.shape == (32,)
        assert env.observation_space.contains(observation)
        assert env.action_space.shape == (7,)
        assert env.state.shape == (22,)
        assert env.control_dt == 10.0
        assert env.model.pid_dt == 2.0
        reference = env.y_sp.copy()
        action = np.asarray(info["episode_spec"]["initial_action"], dtype=np.float32)
        action += np.array([0.1, -0.1, 0.1, -0.1, 0.5, 0.5, 0.5], dtype=np.float32)
        assert env.action_space.contains(action)
        initial_state = env.state
        predicted = env.model.transition(
            initial_state, action, disturbances=env.disturbances, duration=env.control_dt
        )
        np.testing.assert_array_equal(env.state, initial_state)
        observation, reward, terminated, truncated, info = env.step(action)
        np.testing.assert_allclose(env.state, predicted, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(env.y_sp, reference)
        np.testing.assert_array_equal(info["commanded_action"], action)
        assert info["applied_actuator_action"].shape == (7,)
        assert env.observation_space.contains(observation)
        np.testing.assert_allclose(
            observation[-4:] * np.asarray(env.parameters["flow_observation_scale"]),
            [info[f"{name}_flow_m3s"] for name in ("FT101", "FT12", "FT23", "FT34")],
            rtol=1e-6, atol=1e-12,
        )
        assert np.isfinite(reward)
        assert not terminated and not truncated
        assert np.any(np.abs(env.state[8:15]) > 1e-5)

        action[:4] += np.array([-0.05, 0.05, -0.05, 0.05], dtype=np.float32)
        carried_state = env.state
        predicted = env.model.transition(
            carried_state, action, disturbances=env.disturbances, duration=env.control_dt
        )
        cleared_state = carried_state.copy()
        cleared_state[8:15] = 0.0
        cleared_prediction = env.model.transition(
            cleared_state, action, disturbances=env.disturbances, duration=env.control_dt
        )
        env.step(action)
        np.testing.assert_allclose(env.state, predicted, rtol=0, atol=1e-9)
        assert not np.allclose(env.state[8:15], cleared_prediction[8:15])
        np.testing.assert_array_equal(env.y_sp, reference)


@pytest.mark.parametrize("scenario", ["experimental/cascade"])
def test_setpoint_mpc_predicts_without_mutating_the_live_process(scenario):
    with aiogym.make_env(scenario, control="setpoint") as env:
        observation, info = env.reset(seed=3)
        action = np.asarray(info["episode_spec"]["initial_action"], dtype=np.float32)
        action[0] += 0.1
        observation, _, _, _, info = env.step(action)
        policy = aiogym.make_controller("mpc", env=env, config={"prediction_horizon": 2})
        state, plant_state = env.state, env.plant_env.unwrapped.state
        action = policy.act(observation, {"reference": info["reference"]})
        assert env.action_space.contains(action)
        np.testing.assert_array_equal(env.state, state)
        np.testing.assert_array_equal(env.plant_env.unwrapped.state, plant_state)
        metadata = policy.metadata()
        assert metadata["linearization"] == "discrete_transition"
        assert metadata["control_dt"] == env.control_dt


@pytest.mark.parametrize("continuing", [False, True])
def test_setpoint_time_limit_and_continuing_operation(continuing):
    with aiogym.make_env(
        "experimental/cascade", control="setpoint", continuing=continuing
    ) as env:
        _, info = env.reset(seed=5)
        assert env.episode_steps == 120
        action = np.asarray(info["episode_spec"]["initial_action"], dtype=np.float32)
        for step in range(121 if continuing else 120):
            observation, reward, terminated, truncated, info = env.step(action)
            assert not terminated
            assert truncated == (not continuing and step == 119)
        assert env.observation_space.contains(observation)
        assert np.isfinite(reward)
        assert info["step_index"] == (121 if continuing else 120)


def test_continuing_setpoint_operation_still_terminates_on_safety_violation():
    model = CascadeModel()
    state = model.initial_state()
    state[6] = model.parameter("reservoir_capacity")
    with aiogym.make_env(
        "experimental/cascade", control="setpoint", continuing=True, initial_state=state
    ) as env:
        _, info = env.reset(seed=2)
        action = np.asarray(info["episode_spec"]["initial_action"], dtype=np.float32)
        action[:4] = [2.0, 4.0, 4.0, 6.0]
        policy = aiogym.make_controller("hold", env=env, config={"action": action})
        episode = rollout(env, policy, seed=2, max_steps=1)
        transition = episode.transitions[0]
        info = transition.info
        assert transition.terminated and not transition.truncated
        assert info["constraint_costs"]["reservoir_overflow_limit"] > 0.0
        assert info["reward_terms"]["safety"] < 0.0
        assert np.isfinite(transition.reward)
        assert 0.0 < transition.physical_time < env.control_dt
        metrics = env.reward.episode_metric_function(env, episode)
        assert metrics["time_to_violation"] == transition.physical_time


def test_setpoint_parameter_reset_keeps_descriptions_and_metadata_consistent():
    with aiogym.make_env(
        "experimental/cascade", control="setpoint", continuing=True
    ) as env:
        env.reset(seed=6)
        env.set_parameters({"heat_loss_coefficient": [45.0, 45.0, 45.0]})
        assert env.describe()["episode"]["status"] == "reset_required"
        with pytest.raises(RuntimeError, match="reset"):
            env.step(np.asarray(env.episode.initial_action, dtype=np.float32))
        observation, info = env.reset(seed=6)
        assert env.observation_space.contains(observation)
        assert env.parameters["heat_loss_coefficient"] == (45.0, 45.0, 45.0)
        assert env.model.plant is env.plant_env.unwrapped.model
        assert env.continuing
        metadata = environment_metadata(env)
        assert metadata["control"] == "setpoint"
        assert metadata["continuing"] is True
        assert metadata["observation_shape"] == [32]
        assert metadata["action_shape"] == [7]
        assert metadata["policy_interface"]["pid_control_dt"] == 2.0
        description = env.describe()
        assert description["environment"]["control_dt"] == 10.0
        assert description["configuration"]["pid_control_dt"] == 2.0
        assert [row["unit"] for row in description["actions"].values()] == ["L/min"] * 4 + ["degC"] * 3
        assert description["actions"]["T2_SP"]["enabled"] is False
        action = np.asarray(info["episode_spec"]["initial_action"], dtype=np.float32)
        observation, _, terminated, truncated, _ = env.step(action)
        assert env.observation_space.contains(observation)
        assert not terminated and not truncated
