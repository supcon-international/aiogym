"""Experimental names use the same environment API without local artifacts."""

import pytest

import aiogym


@pytest.mark.parametrize(
    "name,model_id,observations,actions,control_dt,parameter,override,updated",
    [
        ("experimental/cascade", "cascade", 16, 7, 2.0,
         "reservoir_heat_loss_coefficient", 50.0, 45.0),
    ],
)
def test_experimental_environment_and_parameter_updates_need_no_local_files(
    tmp_path, monkeypatch, name, model_id, observations, actions, control_dt,
    parameter, override, updated,
):
    monkeypatch.chdir(tmp_path)
    catalog = aiogym.list_scenarios()
    with aiogym.make_env(name, parameters={parameter: override}) as env:
        assert env.scenario.id == model_id
        assert env.control_dt == control_dt
        assert env.observation_space.shape == (observations,)
        assert env.action_space.shape == (actions,)
        assert env.parameters[parameter] == override
        env.reset(seed=0)
        env.set_parameters({parameter: updated})
        assert env.parameters[parameter] == updated
        with pytest.raises(RuntimeError, match="reset"):
            env.step(env.model.default_action())
        observation, _ = env.reset(seed=0)
        assert observation.shape == (observations,)
    assert aiogym.list_scenarios() == catalog
    assert name not in catalog and model_id not in catalog
