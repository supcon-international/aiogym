from __future__ import annotations

import numpy as np
import pytest

import aiogym


def test_hvac_default_environment_starts_at_a_model_consistent_equilibrium():
    env = aiogym.make_env("hvac")
    try:
        observation, info = env.reset(seed=3)
        model = env.unwrapped.model
        state = model.initial_state()
        action = model.default_action()
        derivative = model.dynamics(state, action, model.default_disturbances())

        assert env.observation_space.shape == (4,)
        assert env.action_space.shape == (2,)
        assert env.observation_space.contains(observation)
        assert state == pytest.approx([22.0, 22.0])
        assert action == pytest.approx([0.7125, 0.7125])
        assert derivative == pytest.approx([0.0, 0.0], abs=1e-12)
        assert info["y"] == pytest.approx([22.0, 22.0])
    finally:
        env.close()


def test_hvac_tracking_cases_start_tracking_one_feasible_target():
    env = aiogym.make_env("hvac", benchmark="tracking")
    specs = []
    try:
        model = env.unwrapped.model
        for seed in range(20):
            _, info = env.reset(seed=seed)
            episode = env.unwrapped.episode
            specs.append(info["episode_spec"])
            start_reference = model.outputs(episode.initial_state)
            references = (start_reference, episode.reference)
            values = np.asarray(references, dtype=float)
            assert episode.horizon == 60
            assert not episode.reference_schedule
            assert np.all((19.0 <= values) & (values <= 25.0))
            assert np.all(np.abs(values[1] - values[0]) >= 1.5)
            assert episode.initial_state == pytest.approx(references[0])
            assert episode.initial_action == pytest.approx(
                model.tracking_steady_state_action(references[0])
            )
            for reference in references:
                action = model.tracking_steady_state_action(reference)
                state = model.tracking_steady_state_state(reference)
                assert action is not None
                assert state is not None
                assert np.all((0.05 <= np.asarray(action)) & (np.asarray(action) <= 0.95))
                assert model.dynamics(
                    state,
                    action,
                    model.default_disturbances(),
                ) == pytest.approx([0.0, 0.0], abs=1e-12)
    finally:
        env.close()
    assert len({repr(spec) for spec in specs}) == len(specs)


@pytest.mark.parametrize(
    "benchmark",
    ("tracking", "disturbance-rejection", "boundary-safety"),
)
@pytest.mark.parametrize("controller_id", ("pid", "mpc"))
@pytest.mark.slow
def test_hvac_baselines_complete_every_formal_horizon(benchmark, controller_id):
    env = aiogym.make_env("hvac", benchmark=benchmark)
    try:
        policy = aiogym.make_controller(controller_id, env=env)
        result = aiogym.evaluate(env=env, policies={"policy": policy}, seeds=(0, 1, 2))["evaluations"]["policy"]
        aggregate = result["aggregate"]
        assert aggregate["safe_completion"]["mean"] == pytest.approx(1.0)
        assert aggregate["unsafe_rate"]["max"] == pytest.approx(0.0)
        assert aggregate["episode_length"]["min"] == pytest.approx(
            env.unwrapped.episode_steps
        )
        assert np.isfinite(aggregate["return"]["median"])
        assert np.isfinite(aggregate["tracking_iae"]["median"])
    finally:
        env.close()
