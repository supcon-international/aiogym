from __future__ import annotations

import json
from dataclasses import replace
from types import MappingProxyType

import pytest

from aiogym import list_benchmarks, list_rewards
from aiogym._catalog import (
    get_scenario,
    list_parameters,
    list_scenarios,
)
from aiogym.core.contracts import Scenario
from aiogym.core.io import write_json
from aiogym.core.specs import Benchmark, EpisodeSpec, Reward


def _reward(state, action, next_state, context):
    del state, action, context
    return -float(next_state[0])


def _metrics(env, episode):
    del env
    return {"return": episode.episode_return}


def test_episode_spec_contains_only_resolved_episode_data():
    episode = EpisodeSpec(
        initial_state=(0.2, 20.0),
        initial_action=(0.5,),
        reference=(0.3,),
        horizon=10,
        disturbances={"gain": 1.0},
        reference_schedule={5: (0.4,)},
        disturbance_schedule={7: {"gain": 0.8}},
    )
    assert set(episode.as_dict()) == {
        "initial_state",
        "initial_action",
        "reference",
        "horizon",
        "disturbances",
        "reference_schedule",
        "disturbance_schedule",
    }
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        EpisodeSpec(**episode.as_dict(), controller="sac")


def test_benchmark_declares_fixed_episode_metrics_and_ranking():
    benchmark = Benchmark(
        id="tracking",
        reward_id="regulation",
        episode_factory=lambda model, rng: EpisodeSpec(
            initial_state=(0.0,),
            initial_action=(0.0,),
            reference=(0.0,),
            horizon=2,
        ),
        metric_function=_metrics,
        ranking_metrics=(("return", "maximize"),),
    )
    assert benchmark.ranking_metrics == (("return", "maximize"),)
    assert benchmark.reward_id == "regulation"

    with pytest.raises(ValueError, match="reward_id"):
        Benchmark(
            id="tracking",
            reward_id="",
            episode_factory=benchmark.episode_factory,
            metric_function=_metrics,
            ranking_metrics=(("return", "maximize"),),
        )


def test_benchmark_case_seed_deterministically_resolves_episode():
    benchmark = Benchmark(
        id="tracking",
        reward_id="regulation",
        episode_factory=lambda model, rng: EpisodeSpec(
            initial_state=(float(rng.uniform()),),
            initial_action=(0.0,),
            reference=(0.0,),
            horizon=2,
        ),
        metric_function=_metrics,
        ranking_metrics=(("return", "maximize"),),
    )
    assert benchmark.make_episode(None, 7) == benchmark.make_episode(None, 7)
    assert benchmark.make_episode(None, 7) != benchmark.make_episode(None, 8)
    with pytest.raises(TypeError, match="case_seed"):
        benchmark.make_episode(None, True)
    with pytest.raises(ValueError, match="case_seed"):
        benchmark.make_episode(None, -1)


def test_reward_is_runtime_function_metric_metadata_and_safety_penalty():
    reward = Reward(
        id="regulation",
        function=_reward,
        episode_metric_function=_metrics,
        primary_metric="return",
        metric_direction="maximize",
        safety_violation_penalty=25.0,
    )
    assert reward.function is _reward
    assert reward.episode_metric_function is _metrics
    assert reward.primary_metric == "return"
    assert reward.metric_direction == "maximize"
    assert reward.safety_violation_penalty == 25.0


def test_reward_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="local name"):
        Reward(id="not/local", function=_reward)
    with pytest.raises(TypeError, match="callable"):
        Reward(id="reward", function=1)
    with pytest.raises(ValueError, match="episode_metric_function"):
        Reward(id="reward", function=_reward, primary_metric="return")
    with pytest.raises(ValueError, match="metric_direction"):
        Reward(id="reward", function=_reward, metric_direction="sideways")
    with pytest.raises(ValueError, match="non-negative"):
        Reward(id="reward", function=_reward, safety_violation_penalty=-1)


def _specs_immutability_reward(*_):
    return 0.0


class ImmutableModel:
    scenario = "immutable"

    def __init__(self, parameters=None):
        if parameters:
            raise ValueError("immutable toy has no parameters")


def _episode(_model):
    return EpisodeSpec(
        initial_state=(0.0,),
        initial_action=(0.0,),
        reference=(0.0,),
        horizon=2,
    )


def _benchmarks():
    return {
        name: Benchmark(
            id=name,
            reward_id="regulation",
            episode_factory=lambda model, rng: _episode(model),
            metric_function=_metrics,
            ranking_metrics=(("return", "maximize"),),
        )
        for name in ("tracking", "disturbance-rejection", "boundary-safety")
    }


def test_episode_inputs_and_nested_schedules_are_defensively_immutable():
    disturbances = {"ambient": 18.0}
    schedule = {2: {"ambient": 17.0}}
    episode = EpisodeSpec(
        initial_state=(0.1, 20.0),
        initial_action=(0.0,),
        reference=(0.2, 25.0),
        horizon=10,
        disturbances=disturbances,
        disturbance_schedule=schedule,
    )
    disturbances["ambient"] = 99.0
    schedule[2]["ambient"] = 99.0
    assert episode.disturbances["ambient"] == 18.0
    assert episode.disturbance_schedule[2]["ambient"] == 17.0
    with pytest.raises(TypeError):
        episode.disturbances["ambient"] = 10.0


def test_scenario_benchmarks_and_rewards_are_read_only_mappings():
    reward = Reward(id="regulation", function=_specs_immutability_reward)
    scenario = Scenario(
        id="immutable",
        make_model=ImmutableModel,
        control_dt=1.0,
        make_default_episode=_episode,
        sample_training_episode=lambda model, rng, reward_id, boundary: (
            _episode(model),
            "tracking",
        ),
        sample_training_disturbance=lambda model, rng: {},
        benchmarks=_benchmarks(),
        rewards={"regulation": reward},
        default_reward="regulation",
    )
    assert isinstance(scenario.benchmarks, MappingProxyType)
    assert isinstance(scenario.rewards, MappingProxyType)
    with pytest.raises(TypeError):
        scenario.benchmarks["other"] = scenario.benchmarks["tracking"]
    with pytest.raises(TypeError):
        scenario.rewards["other"] = reward


def test_scenario_rejects_a_benchmark_with_an_unknown_reward():
    benchmarks = _benchmarks()
    benchmark = benchmarks["tracking"]
    benchmarks["tracking"] = Benchmark(
        id=benchmark.id,
        reward_id="missing",
        episode_factory=benchmark.episode_factory,
        metric_function=benchmark.metric_function,
        ranking_metrics=benchmark.ranking_metrics,
    )
    with pytest.raises(ValueError, match="benchmark reward_id"):
        Scenario(
            id="immutable",
            make_model=ImmutableModel,
            control_dt=1.0,
            make_default_episode=_episode,
            sample_training_episode=lambda model, rng, reward_id, boundary: (
                _episode(model),
                "tracking",
            ),
            sample_training_disturbance=lambda model, rng: {},
            benchmarks=benchmarks,
            rewards={"regulation": Reward(id="regulation", function=_specs_immutability_reward)},
            default_reward="regulation",
        )


class CatalogModel:
    scenario = "catalog-toy"
    parameter_units = {}

    def __init__(self, parameters=None):
        if parameters:
            raise ValueError("catalog toy has no parameters")
        self.resolved_parameters = {}


def _catalog_reward(state, action, next_state, context):
    del state, action, context
    return -abs(float(next_state[0]))


def _scenario():
    reward = Reward(
        id="regulation",
        function=_catalog_reward,
        episode_metric_function=_metrics,
        primary_metric="return",
        metric_direction="maximize",
    )
    return Scenario(
        id="catalog-toy",
        make_model=CatalogModel,
        control_dt=1.0,
        make_default_episode=_episode,
        sample_training_episode=lambda model, rng, reward_id, boundary: (
            _episode(model),
            "tracking",
        ),
        sample_training_disturbance=lambda model, rng: {},
        benchmarks=_benchmarks(),
        rewards={"regulation": reward},
        default_reward="regulation",
    )


def test_explicit_scenario_resolves_without_changing_builtin_catalog():
    scenario = _scenario()
    assert get_scenario(scenario) is scenario
    assert scenario.id not in list_scenarios()
    assert tuple(list_rewards(scenario)) == ("regulation",)
    assert tuple(sorted(list_benchmarks(scenario))) == (
        "boundary-safety",
        "disturbance-rejection",
        "tracking",
    )
    assert list_parameters(scenario=scenario) == ()
    with pytest.raises(KeyError, match="unknown scenario"):
        get_scenario(scenario.id)


def test_atomic_json_is_canonical(tmp_path):
    target = write_json(tmp_path / "identity.json", {"b": 2, "a": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1, "b": 2}
    with pytest.raises(FileExistsError):
        write_json(target, {"a": 1, "b": 2})
    with pytest.raises(ValueError, match="NaN or Infinity"):
        write_json(tmp_path / "invalid.json", {"value": float("nan")})


def test_two_writers_cannot_claim_the_same_frozen_json(tmp_path, monkeypatch):
    import os
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    target = tmp_path / "frozen.json"
    ready = Barrier(2)

    def synchronize(publish):
        def publish_together(source, destination):
            ready.wait(timeout=5)
            return publish(source, destination)
        return publish_together

    for operation in ("link", "replace"):
        monkeypatch.setattr(os, operation, synchronize(getattr(os, operation)))
    with ThreadPoolExecutor(2) as executor:
        futures = [executor.submit(write_json, target, writer) for writer in (0, 1)]
    winner = json.loads(target.read_bytes())
    assert futures[winner].result() == target
    with pytest.raises(FileExistsError):
        futures[1 - winner].result()
    assert list(tmp_path.iterdir()) == [target]


def test_definition_lookup_does_not_construct_models_or_episodes():
    def unexpected_factory(*args):
        raise AssertionError("lookup must not perform numerical initialization")

    original = _scenario()
    scenario = replace(
        original,
        make_model=unexpected_factory,
        make_default_episode=unexpected_factory,
        benchmarks={
            name: replace(benchmark, episode_factory=unexpected_factory)
            for name, benchmark in original.benchmarks.items()
        },
    )
    assert get_scenario(scenario) is scenario
    assert tuple(list_rewards(scenario)) == ("regulation",)
    assert len(list_benchmarks(scenario=scenario)) == 3
