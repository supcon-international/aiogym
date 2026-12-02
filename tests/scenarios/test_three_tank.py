from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import aiogym
from aiogym import DatasetReader, collect, evaluate, list_benchmarks, make_env
from aiogym.scenarios.three_tank import BENCHMARKS, sample_training_disturbance
from aiogym.scenarios.three_tank.model import (
    NOMINAL_FLOW_M3S,
    ThreeTankModel,
)


def test_three_tank_default_training_episode_tracks_benchmark_seed_zero_at_reset():
    env = make_env("three_tank")
    benchmark_env = make_env("three_tank", benchmark="tracking")
    try:
        base_env = env.unwrapped
        episode = base_env.default_episode
        _, benchmark_info = benchmark_env.reset(seed=0)
        initial_output = np.asarray(base_env.model.outputs(episode.initial_state))

        assert base_env.benchmark is None
        assert base_env.episode_family == "default"
        assert episode.horizon == 600
        assert not episode.reference_schedule
        assert episode == benchmark_env.unwrapped.episode
        assert benchmark_info["episode_parameters"] == {"case_seed": 0}

        start_action = base_env.model.tracking_steady_state_action(initial_output)
        target_action = base_env.model.tracking_steady_state_action(episode.reference)
        assert start_action is not None
        assert target_action is not None
        for action in (start_action, target_action):
            assert np.all(np.asarray(action) > 0.0)
            assert np.all(np.asarray(action) < 1.0)
        assert np.all(np.abs(np.asarray(episode.reference) - initial_output) >= 0.05)
    finally:
        env.close()
        benchmark_env.close()


def test_three_tank_regulation_tracks_only_levels():
    env = make_env("three_tank")
    try:
        env.reset(seed=0)
        model = env.unwrapped.model
        action = np.asarray(model.tracking_steady_state_action(env.unwrapped.y_sp))
        _, reward, terminated, truncated, info = env.step(action)

        assert not terminated
        assert not truncated
        assert reward == pytest.approx(sum(info["reward_terms"].values()))
        assert info["reward_terms"]["tracking_error"] < 0.0

        equilibrium_state = np.asarray(env.unwrapped.default_episode.initial_state)
        reference = np.asarray(env.unwrapped.default_episode.reference)
        target_action = np.asarray(model.tracking_steady_state_action(reference))
        context = {
            "model": model,
            "reference": reference,
            "control_dt": 1.0,
            "disturbances": model.default_disturbances(),
            "episode": env.unwrapped.default_episode,
            "step_index": 0,
            "previous_applied_action": target_action.copy(),
            "constraint_costs": {},
        }
        target_state = np.asarray(
            model.tracking_steady_state_state(reference), dtype=float
        )
        raised_level_state = target_state.copy()
        raised_level_state[2] += 0.1
        one_level_error, _ = env.unwrapped.reward.function(
            equilibrium_state,
            target_action,
            raised_level_state,
            context,
        )
        assert one_level_error == pytest.approx(-1.0 / 3.0)

        shifted_action = target_action.copy()
        shifted_action[0] += 0.1
        action_penalty, terms = env.unwrapped.reward.function(
            equilibrium_state,
            shifted_action,
            target_state,
            context,
        )
        assert terms["tracking_error"] == pytest.approx(0.0)
        assert terms["early_termination"] == pytest.approx(0.0)
        assert terms["slew"] == pytest.approx(-0.0025)
        assert "feedforward" not in terms
        assert action_penalty == pytest.approx(-0.0025)

        unchanged_action_reward, unchanged_terms = env.unwrapped.reward.function(
            equilibrium_state,
            target_action,
            target_state,
            context,
        )
        assert unchanged_terms["slew"] == pytest.approx(0.0)
        assert unchanged_action_reward == pytest.approx(0.0)

        unsafe_context = {
            **context,
            "step_index": 70,
            "constraint_costs": {"negative_level": 1.0},
        }
        unsafe_reward, unsafe_terms = env.unwrapped.reward.function(
            equilibrium_state,
            target_action,
            target_state,
            unsafe_context,
        )
        assert unsafe_terms["early_termination"] == pytest.approx(-1058.0)
        assert unsafe_reward == pytest.approx(-1058.0)
    finally:
        env.close()


def test_three_tank_tracking_cases_start_tracking_one_feasible_target():
    env = make_env("three_tank", benchmark="tracking")
    specs = []
    moves = []
    try:
        for seed in range(20):
            _, info = env.reset(seed=seed)
            episode = env.unwrapped.episode
            specs.append(info["episode_spec"])
            start_reference = env.unwrapped.model.outputs(episode.initial_state)
            references = [start_reference, episode.reference]
            level_sets = [np.asarray(reference) for reference in references]

            assert episode.horizon == 600
            assert not episode.reference_schedule
            assert all(
                np.all((0.125 <= levels) & (levels <= 0.4))
                for levels in level_sets
            )
            move = np.abs(level_sets[1] - level_sets[0])
            assert np.all(move >= 0.05)
            moves.extend(move.tolist())

            actions = [
                env.unwrapped.model.tracking_steady_state_action(reference)
                for reference in references
            ]
            assert all(action is not None for action in actions)
            assert all(
                np.all((0.02 <= np.asarray(action)) & (np.asarray(action) <= 0.85))
                for action in actions
            )
            assert actions[1][0] == pytest.approx(actions[0][0])
            flow_lpm = (
                env.unwrapped.model.step_info(
                    episode.initial_state,
                    episode.initial_action,
                    episode.disturbances,
                )["P101_flow_m3s"]
                * 60000.0
            )
            assert 3.0 <= flow_lpm <= 8.0
            derivative = env.unwrapped.model.dynamics(
                episode.initial_state,
                episode.initial_action,
                episode.disturbances,
            )
            assert max(abs(float(value)) for value in derivative) < 1e-10
    finally:
        env.close()
    assert len({repr(spec) for spec in specs}) == len(specs)
    assert max(moves) > 0.12


def test_three_tank_benchmarks_rank_safety_before_return():
    for benchmark in list_benchmarks("three_tank"):
        env = make_env("three_tank", benchmark=benchmark)
        try:
            assert env.unwrapped.benchmark.ranking_metrics == (
                ("unsafe_rate", "minimize"),
                ("return", "maximize"),
            )
        finally:
            env.close()


def test_default_geometry_and_equipment_parameters():
    model = ThreeTankModel()
    assert model.parameter("area") == [0.09, 0.09, 0.09]
    assert model.parameter("height_max") == [0.5, 0.5, 0.5]
    assert model.parameter("pump_power_max") == 370.0
    assert model.parameter("pump_flow_max") == pytest.approx(25.0 / 60000.0)
    assert model.parameter("cv_bypass") == pytest.approx([4.0e-5] * 3)
    assert model.parameter("flow_observation_scale") == pytest.approx(
        [10.0 / 60000.0] * 4
    )
    assert model.parameter("nominal_level") == pytest.approx(0.225)
    assert NOMINAL_FLOW_M3S == pytest.approx(3.0 / 60000.0)


def test_public_actions_match_installed_bom_only():
    env = aiogym.make_env("three_tank", reward="regulation")
    try:
        assert [row["name"] for row in env.model.action_schema()] == [
            "pump_P101",
            "valve_V12",
            "valve_V23",
            "valve_V34",
        ]
        assert env.action_space.shape == (4,)
    finally:
        env.close()


def test_default_operating_point_is_a_model_equilibrium():
    model = ThreeTankModel()
    equilibrium = model.nominal_steady_state()
    assert equilibrium["feasible"]
    derivative = model.dynamics(
        equilibrium["state"],
        equilibrium["action"],
        model.default_disturbances(),
    )
    assert max(abs(float(value)) for value in derivative) < 1e-10


def test_45_litre_inventory_preserves_nominal_hydraulic_safety_margin():
    model = ThreeTankModel()
    levels = model.initial_state()
    assert levels == pytest.approx([0.225, 0.225, 0.225])
    trips = model.parameter("high_level_trip")
    assert all(level < trips[index] for index, level in enumerate(levels))


def test_disturbance_benchmark_adds_seeded_bypasses_to_matching_tracking_case():
    model = ThreeTankModel()
    modes = Counter()
    single_branches = Counter()
    simultaneous_pairs = Counter()
    simultaneous_triples = 0
    for seed in range(20):
        episode = BENCHMARKS["disturbance-rejection"].make_episode(model, seed)
        paired = BENCHMARKS["tracking"].make_episode(model, seed)
        assert episode.initial_state == pytest.approx(paired.initial_state)
        assert episode.initial_action == pytest.approx(paired.initial_action)
        assert episode.reference == pytest.approx(paired.reference)
        assert not episode.reference_schedule
        assert episode.horizon == 600
        assert all(
            set(changes) <= {"bv12_open", "bv23_open", "bv34_open"}
            for changes in episode.disturbance_schedule.values()
        )

        branch_events = {}
        for name in ("bv12_open", "bv23_open", "bv34_open"):
            events = [
                (step, changes[name])
                for step, changes in episode.disturbance_schedule.items()
                if name in changes
            ]
            if events:
                assert len(events) == 2
                assert events[0][1] == 1.0
                assert events[1][0] == events[0][0] + 360
                assert events[1][1] == 0.0
                branch_events[name] = events
        opens = sorted((events[0][0], name) for name, events in branch_events.items())
        if len(opens) == 1:
            modes["single"] += 1
            start, name = opens[0]
            assert 30 <= start <= 90
            single_branches[name] += 1
        elif len(opens) == 2 and opens[0][0] == opens[1][0]:
            modes["simultaneous-pair"] += 1
            assert 30 <= opens[0][0] <= 90
            simultaneous_pairs[tuple(sorted(name for _, name in opens))] += 1
        elif len(opens) == 3 and len({step for step, _ in opens}) == 1:
            modes["simultaneous-triple"] += 1
            simultaneous_triples += 1
            assert 30 <= opens[0][0] <= 90
        else:
            raise AssertionError(f"unexpected bypass event pattern: {opens}")

        open_step, close_step = sorted(episode.disturbance_schedule)
        assert close_step == open_step + 360

        flow = model.process_info(
            episode.initial_state,
            episode.initial_action,
            episode.disturbances,
        )["P101_flow_m3s"]
        assert 3.0 <= flow * 60000.0 <= 8.0
        persistent = dict(episode.disturbances)
        persistent.update(episode.disturbance_schedule[open_step])
        target = model.nominal_steady_state(
            levels=episode.reference,
            flow=flow,
            env=persistent,
        )
        assert target["feasible"]
        derivative = model.dynamics(target["state"], target["action"], persistent)
        assert max(abs(float(value)) for value in derivative) < 1e-10
        restored = dict(persistent)
        restored.update(episode.disturbance_schedule[close_step])
        restored_target = model.nominal_steady_state(
            levels=episode.reference,
            flow=flow,
            env=restored,
        )
        assert restored_target["feasible"]

    assert modes == {
        "single": 6,
        "simultaneous-pair": 9,
        "simultaneous-triple": 5,
    }
    assert set(single_branches) == {"bv12_open", "bv23_open", "bv34_open"}
    assert set(simultaneous_pairs) == {
        ("bv12_open", "bv23_open"),
        ("bv12_open", "bv34_open"),
        ("bv23_open", "bv34_open"),
    }
    assert simultaneous_triples == 5


def test_bypass_and_operating_flow_ranges_are_physically_separated():
    model = ThreeTankModel()
    levels = (0.125, 0.4)
    bypass_l_min = [
        model.parameter("cv_bypass")[0]
        * np.sqrt(level + model.parameter("gravity_drop")[0])
        * 60000.0
        for level in levels
    ]
    valve_l_min_at_benchmark_limit = (
        model.parameter("cv_valves")[0]
        * 0.85
        * np.sqrt(levels[0] + model.parameter("gravity_drop")[0])
        * 60000.0
    )
    assert bypass_l_min == pytest.approx([1.56460858, 2.00798406])
    assert valve_l_min_at_benchmark_limit == pytest.approx(16.62396613)


def test_disturbance_benchmark_uses_whole_episode_tracking_metrics_only():
    env = aiogym.make_env("three_tank", benchmark="disturbance-rejection")
    try:
        result = aiogym.evaluate(env=env, policies={"policy": "pid"}, seeds=(0,))["evaluations"]["policy"]
    finally:
        env.close()

    metrics = result["episodes"][0]["metrics"]
    expected = {"tracking_iae", "final_error", "settling_time", "return"}
    assert expected <= set(metrics)
    assert "disturbance_iae" not in metrics
    assert "recovery_time" not in metrics
    assert not any(name.startswith(("bypass_", "post_bypass_")) for name in metrics)


def test_state_and_output_are_the_three_liquid_levels():
    model = ThreeTankModel()
    assert len(model.initial_state()) == 3
    assert model.outputs(model.initial_state()) == pytest.approx(
        [0.225, 0.225, 0.225]
    )


def test_observation_measurement_round_trip_preserves_state_and_output_order():
    model = ThreeTankModel()
    state = [0.10, 0.20, 0.30]
    reference = model.outputs(state)
    observation = model.observation(
        state,
        reference,
        model.default_action(),
        model.default_disturbances(),
    )
    observation_with_other_previous_action = model.observation(
        state,
        reference,
        [0.0] * 4,
        model.default_disturbances(),
    )

    measurement = model.measurement_from_observation(
        observation,
        model.default_disturbances(),
    )

    assert measurement["x"] == pytest.approx(state)
    assert measurement["y"] == pytest.approx(model.outputs(state))
    assert observation_with_other_previous_action[:3] == pytest.approx(observation[:3])
    assert observation_with_other_previous_action[3:7] == pytest.approx([0.0] * 4)
    assert observation_with_other_previous_action[7:] == pytest.approx(observation[7:])
    assert observation[3:7] != pytest.approx([0.0] * 4)
    assert measurement["flow_measurement_m3s"] == pytest.approx(
        np.asarray(observation[3:7]) * np.asarray(model.parameter("flow_observation_scale"))
    )
    assert len(observation) == 10
    assert [row["kind"] for row in model.observation_schema()] == [
        *("measurement",) * 7,
        *("reference",) * 3,
    ]


def test_v34_and_passive_overflows_return_to_reservoir():
    model = ThreeTankModel()
    state = [0.48, 0.30, 0.30]
    derivative = model.dynamics(state, [0.0, 0.0, 0.0, 0.0])
    assert derivative[0] < 0.0
    assert derivative[1] == pytest.approx(0.0)
    assert derivative[2] == pytest.approx(0.0)

    open_v34 = model.dynamics(
        model.initial_state(), [0.0, 0.0, 0.0, 1.0]
    )
    assert open_v34[2] < 0.0


def test_reservoir_interlock_gates_pump():
    model = ThreeTankModel()
    action = [1.0] * 4
    dry = model.step_info(
        model.initial_state(),
        action,
        {**model.default_disturbances(), "reservoir_available": 0.0},
    )
    assert not dry["P101_enabled"]
    assert dry["P101_flow_m3s"] == 0.0


def test_binary_bypass_adds_a_bounded_parallel_transfer_flow():
    model = ThreeTankModel()
    action = model.default_action()
    nominal = model.process_info(model.initial_state(), action)
    disturbed = model.process_info(
        model.initial_state(),
        action,
        {**model.default_disturbances(), "bv12_open": 1.0},
    )
    added_l_min = disturbed["BV12_flow_m3s"] * 60000.0
    assert added_l_min == pytest.approx(1.738965, rel=1e-5)
    assert disturbed["BV12_flow_m3s"] * 60000.0 == pytest.approx(
        added_l_min
    )
    assert disturbed["BV23_flow_m3s"] == 0.0
    assert disturbed["BV34_flow_m3s"] == 0.0
    assert disturbed["V12_flow_m3s"] == pytest.approx(nominal["V12_flow_m3s"])
    assert disturbed["FT12_flow_m3s"] == pytest.approx(nominal["FT12_flow_m3s"])
    closed_observation = model.observation(
        model.initial_state(),
        model.default_setpoint_vector(),
        action,
        model.default_disturbances(),
    )
    open_observation = model.observation(
        model.initial_state(),
        model.default_setpoint_vector(),
        action,
        {**model.default_disturbances(), "bv12_open": 1.0},
    )
    assert open_observation[3] == pytest.approx(closed_observation[3])
    assert open_observation[4] == pytest.approx(closed_observation[4])
    assert open_observation[5] == pytest.approx(closed_observation[5])
    assert open_observation[6] == pytest.approx(closed_observation[6])

    outlet_bypass = model.process_info(
        model.initial_state(),
        action,
        {**model.default_disturbances(), "bv34_open": 1.0},
    )
    assert outlet_bypass["FT34_flow_m3s"] == pytest.approx(
        nominal["FT34_flow_m3s"]
    )
    assert outlet_bypass["V34_flow_m3s"] == pytest.approx(nominal["V34_flow_m3s"])
    assert model.dynamics(
        model.initial_state(),
        action,
        {**model.default_disturbances(), "bv34_open": 1.0},
    )[2] < model.dynamics(model.initial_state(), action)[2]
    with pytest.raises(ValueError, match="must be binary"):
        model.dynamics(
            model.initial_state(),
            action,
            {**model.default_disturbances(), "bv12_open": 0.5},
        )


def test_three_tank_environment_applies_requested_action_without_slew():
    env = aiogym.make_env("three_tank", benchmark="tracking")
    try:
        env.reset(seed=8)
        requested = np.asarray([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        _, _, _, _, info = env.step(requested)
        assert env.unwrapped.model.action_slew_limits() is None
        assert info["applied_action"] == pytest.approx(requested)
    finally:
        env.close()


def test_tracking_steady_state_action_matches_nominal_and_disturbance_context():
    model = ThreeTankModel()
    reference = model.default_setpoint_vector()
    nominal = model.tracking_steady_state_action(reference)
    assert nominal == pytest.approx(model.default_action())

    level = model.parameter("nominal_level")
    hydraulic = model.tracking_steady_state_action([level] * 3)
    assert hydraulic is not None
    assert hydraulic[-1] == pytest.approx(nominal[-1])

    reduced_capacity = model.tracking_steady_state_action(
        reference,
        {**model.default_disturbances(), "pump_flow_factor": 0.85},
    )
    assert reduced_capacity is not None
    assert reduced_capacity[0] > nominal[0]
    assert reduced_capacity[1:4] == pytest.approx(nominal[1:4])

    reduced_v23 = model.tracking_steady_state_action(
        reference,
        {**model.default_disturbances(), "v23_flow_factor": 0.8},
    )
    assert reduced_v23 is not None
    assert reduced_v23[2] > nominal[2]
    assert reduced_v23[:2] == pytest.approx(nominal[:2])
    assert reduced_v23[3:] == pytest.approx(nominal[3:])


def _randomized_env():
    return make_env(
        "three_tank",
        randomize=True,
        noise=True,
        delay=True,
        fault={"probability": 1.0},
    )


def test_randomization_is_seeded_and_records_resolved_episode_and_channels():
    first = _randomized_env()
    second = _randomized_env()
    different = _randomized_env()
    try:
        first_observation, first_info = first.reset(seed=41)
        second_observation, second_info = second.reset(seed=41)
        different_observation, different_info = different.reset(seed=42)
        assert np.array_equal(first_observation, second_observation)
        assert first_info["episode_spec"] == second_info["episode_spec"]
        assert first_info["runtime_variation"] == second_info["runtime_variation"]
        assert not np.array_equal(first_observation, different_observation)
        assert first_info["episode_spec"] != different_info["episode_spec"]
        assert first_info["episode_family"] == "tracking"
        variation = first_info["runtime_variation"]
        assert 0 <= variation["action_delay_steps"] <= 1
        assert 0 <= variation["observation_delay_steps"] <= 2
        assert variation["fault"]["kind"] == "loss-of-effectiveness"
    finally:
        first.close()
        second.close()
        different.close()


def test_episode_sampling_rng_is_independent_from_channel_options():
    plain = make_env("three_tank", randomize=True)
    varied = make_env("three_tank", randomize=True, noise=True, delay=True, fault=True)
    try:
        _, plain_info = plain.reset(seed=19)
        _, varied_info = varied.reset(seed=19)
    finally:
        plain.close()
        varied.close()
    assert plain_info["episode_family"] == varied_info["episode_family"]
    assert plain_info["episode_spec"] == varied_info["episode_spec"]


@pytest.mark.parametrize(
    ("scenario", "start_bounds", "duration_bounds", "factor_bounds"),
    (
        ("quadruple", (36, 72), (36, 72), (0.78, 0.94)),
        ("three_tank", (30, 90), (360, 360), None),
    ),
)
def test_physical_disturbance_is_seeded_and_changes_model_dynamics(
    scenario,
    start_bounds,
    duration_bounds,
    factor_bounds,
):
    clean = make_env(scenario)
    first = make_env(scenario, disturbance=True)
    repeated = make_env(scenario, disturbance=True)
    different = make_env(scenario, disturbance=True)
    try:
        clean_observation, clean_info = clean.reset(seed=23)
        first_observation, first_info = first.reset(seed=23)
        _, repeated_info = repeated.reset(seed=23)
        _, different_info = different.reset(seed=24)

        schedule = first_info["episode_spec"]["disturbance_schedule"]
        assert schedule == repeated_info["episode_spec"]["disturbance_schedule"]
        assert schedule != different_info["episode_spec"]["disturbance_schedule"]
        assert np.array_equal(first_observation, clean_observation)
        assert first_info["episode_family"] == "tracking"
        assert first.unwrapped.runtime_config["disturbance"] is True

        if scenario == "three_tank":
            assert all(
                set(values) <= {"bv12_open", "bv23_open", "bv34_open"}
                for values in schedule.values()
            )
            bypass_steps = sorted(
                int(step)
                for step, values in schedule.items()
                if {"bv12_open", "bv23_open", "bv34_open"} & set(values)
            )
            assert len(bypass_steps) == 2
            start, end = bypass_steps
            active_names = set(schedule[str(start)])
            assert 1 <= len(active_names) <= 3
            assert active_names <= {"bv12_open", "bv23_open", "bv34_open"}
            assert schedule[str(start)] == {name: 1.0 for name in active_names}
            assert schedule[str(end)] == {name: 0.0 for name in active_names}
            changed = {
                **clean.unwrapped.model.default_disturbances(),
                **{name: 1.0 for name in active_names},
            }
        else:
            pump_steps = sorted(
                int(step)
                for step, values in schedule.items()
                if "pump_flow_factor" in values
            )
            start, end = pump_steps
            factor = schedule[str(start)]["pump_flow_factor"]
            assert factor_bounds is not None
            assert factor_bounds[0] <= factor <= factor_bounds[1]
            assert schedule[str(end)]["pump_flow_factor"] == 1.0
            changed = {
                **clean.unwrapped.model.default_disturbances(),
                "pump_flow_factor": factor,
            }

        assert start_bounds[0] <= start <= start_bounds[1]
        assert duration_bounds[0] <= end - start <= duration_bounds[1]

        state = np.asarray(clean_info["episode_spec"]["initial_state"], dtype=float)
        action = np.asarray(clean_info["episode_spec"]["initial_action"], dtype=float)
        defaults = clean.unwrapped.model.default_disturbances()
        nominal_derivative = clean.unwrapped.model.dynamics(state, action, defaults)
        disturbed_derivative = clean.unwrapped.model.dynamics(state, action, changed)
        assert not np.allclose(disturbed_derivative, nominal_derivative)
    finally:
        clean.close()
        first.close()
        repeated.close()
        different.close()


def test_disturbance_rng_does_not_change_randomized_tracking_condition():
    plain = make_env("three_tank", randomize=True)
    disturbed = make_env("three_tank", randomize=True, disturbance=True)
    try:
        _, plain_info = plain.reset(seed=29)
        _, disturbed_info = disturbed.reset(seed=29)
    finally:
        plain.close()
        disturbed.close()
    disturbed_spec = dict(disturbed_info["episode_spec"])
    assert disturbed_spec["disturbance_schedule"]
    disturbed_spec["disturbance_schedule"] = {}
    assert disturbed_spec == plain_info["episode_spec"]


def test_three_tank_training_disturbance_samples_single_pair_and_triple_bypasses():
    # Select each branch directly instead of searching hundreds of seeded episodes.
    for draws, branches in (
        ((0, 0, 30), ("12",)),
        ((1, 1, 30), ("23",)),
        ((2, 2, 30), ("34",)),
        ((3, 0, 30), ("23", "34")),
        ((4, 1, 30), ("12", "34")),
        ((6, 2, 30), ("12", "23")),
        ((7, 30), ("12", "23", "34")),
    ):
        rng = SimpleNamespace(integers=Mock(side_effect=draws))
        assert sample_training_disturbance(None, rng) == {
            30: {f"bv{branch}_open": 1.0 for branch in branches},
            390: {f"bv{branch}_open": 0.0 for branch in branches},
        }


def test_randomize_defaults_to_interior_tracking_only():
    env = make_env("three_tank", randomize=True)
    try:
        reset_infos = [env.reset(seed=seed)[1] for seed in (0, 1, 2)]
    finally:
        env.close()
    assert {info["episode_family"] for info in reset_infos} == {"tracking"}
    assert {
        info["episode_parameters"]["initial_family"] for info in reset_infos
    } == {"interior"}
    assert all(not info["episode_spec"]["disturbance_schedule"] for info in reset_infos)
    for info in reset_infos:
        spec = info["episode_spec"]
        assert spec["horizon"] == 600
        assert not spec["reference_schedule"]
        start = np.asarray(spec["initial_state"], dtype=float)
        target = spec["reference"]
        level_move = np.abs(np.asarray(target, dtype=float) - np.asarray(start))
        assert np.all(level_move >= 0.05)


def test_boundary_probability_selects_the_training_family_at_its_threshold():
    env = make_env("three_tank", randomize=True, boundary_probability=0.30)
    sampler = Mock(return_value=(env.unwrapped.default_episode, "interior"))
    env._episode_sampler = sampler
    try:
        for draw, expected_boundary in ((0.299, True), (0.30, False)):
            env._boundary_rng = SimpleNamespace(random=Mock(return_value=draw))
            env.reset()
            assert sampler.call_args.args[-1] is expected_boundary
    finally:
        env.close()


def test_boundary_selection_rng_does_not_change_tracking_targets():
    interior = make_env("three_tank", randomize=True)
    boundary = make_env(
        "three_tank", randomize=True, boundary_probability=1.0
    )
    try:
        for seed in range(20):
            _, interior_info = interior.reset(seed=seed)
            _, boundary_info = boundary.reset(seed=seed)
            assert (
                interior_info["episode_spec"]["reference"]
                == boundary_info["episode_spec"]["reference"]
            )
            assert interior_info["episode_parameters"]["initial_family"] == "interior"
            assert (
                boundary_info["episode_parameters"]["initial_family"]
                == "boundary-prerun"
            )
    finally:
        interior.close()
        boundary.close()


def test_base_environment_does_not_randomize_automatically():
    env = make_env("three_tank")
    try:
        first_observation, first_info = env.reset(seed=1)
        second_observation, second_info = env.reset(seed=2)
    finally:
        env.close()
    assert np.array_equal(first_observation, second_observation)
    assert first_info["episode_spec"] == second_info["episode_spec"]
    assert first_info["episode_family"] == second_info["episode_family"] == "default"


def test_sampled_tracking_target_is_active_at_reset():
    env = make_env("three_tank", randomize=True)
    try:
        _, reset_info = env.reset(seed=0)
        spec = reset_info["episode_spec"]
        target = spec["reference"]
        initial = spec["initial_state"]
        initial_action = np.asarray(
            spec["initial_action"], dtype=float
        )
        assert spec["horizon"] == 600
        assert not spec["reference_schedule"]
        assert np.all(0.125 <= np.asarray(initial))
        assert np.all(np.asarray(initial) <= 0.4)
        assert np.all(0.125 <= np.asarray(target))
        assert np.all(np.asarray(target) <= 0.4)
        assert np.all(np.abs(np.asarray(target) - np.asarray(initial)) >= 0.05)
        assert np.all((0.02 <= initial_action) & (initial_action <= 0.85))
        flow_lpm = (
            env.unwrapped.model.step_info(
                reset_info["episode_spec"]["initial_state"],
                initial_action,
                env.unwrapped.model.default_disturbances(),
            )["P101_flow_m3s"]
            * 60000.0
        )
        assert 1.0 <= flow_lpm <= 6.0
        assert np.allclose(env.unwrapped.y_sp, target)
    finally:
        env.close()


def test_randomized_direct_action_dataset_keeps_episode_metadata(tmp_path):
    env = make_env("three_tank", randomize=True)
    try:
        result = collect(
            env=env,
            policy="random",
            episodes=1,
            seed=17,
            max_steps=2,
            output=tmp_path / "tank3-dataset",
        )
    finally:
        env.close()
    episode = DatasetReader(result["path"])[0]
    assert episode.metadata["episode_family"] == "tracking"
    assert episode.metadata["episode_parameters"]["initial_family"] == "interior"
    assert episode.metadata["episode_spec"]["horizon"] > 0
    assert episode.array("action").shape == (2, 4)
    assert episode.array("channel_action").shape == (2, 4)


def test_randomized_direct_action_environment_uses_the_standard_evaluator():
    env = make_env("three_tank", randomize=True)
    try:
        result = evaluate(
            env=env,
            policies={"policy": "random"},
            seeds=[3, 4],
            max_steps=2,
        )["evaluations"]["policy"]
    finally:
        env.close()
    assert result["seeds"] == [3, 4]
    assert [episode["length"] for episode in result["episodes"]] == [2, 2]
    assert "tracking_ise" in result["aggregate"]
