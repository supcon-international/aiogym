"""Shared setpoint execution and closed-loop prediction for process scenarios."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math

import gymnasium as gym
import numpy as np

from .env import ProcessControlEnv, make_env, validate_episode
from .model import PhysicsModelBase, apply_action_slew, integrate_process_state, pid_step
from .specs import EpisodeSpec
from .variations import (
    ActionChannelWrapper, ObservationChannelWrapper,
    resolve_delay_option, resolve_noise_option,
)


class SetpointModel(PhysicsModelBase):
    """Physical state plus PI integrals and the last applied actuator commands.

    Scenarios supply feedback(), action definitions, gains, error spans, a
    decision/PID period ratio and upper-controller defaults. Local loops use
    PI (PID with D=0); the pure PID kernel is also used by PIDPolicy.
    """

    def __init__(self, plant, pid_dt, *, kp, ki, error_span):
        self.plant, self.pid_dt = plant, pid_dt
        self.scenario = plant.scenario
        for name in (
            "p", "resolved_parameters", "parameter_units", "parameter_metadata",
            "_parameter_defaults", "input_disturbances", "dt_micro",
            "output_names", "output_units", "output_bounds", "variable_descriptions",
        ):
            setattr(self, name, getattr(plant, name))
        self.kp, self.ki = np.asarray(kp), np.asarray(ki)
        self.kd = np.zeros_like(self.kp)
        self.bias = np.asarray(plant.default_action(), dtype=float)
        actuator_rows = plant.action_schema()
        n, m = len(plant.state_schema()), len(actuator_rows)
        self.physical = slice(0, n)
        self.integral = slice(n, n + m)
        self.actuator = slice(n + m, n + 2 * m)
        self.actuator_low = np.array([row["low"] for row in actuator_rows])
        self.actuator_high = np.array([row["high"] for row in actuator_rows])
        # Conditional anti-windup accepts updates within or toward the output box.
        integral_bound = (np.maximum(abs(self.actuator_low), abs(self.actuator_high))
                          + abs(self.bias) + (abs(self.kp) + pid_dt * abs(self.ki)) @ error_span)
        rows = [
            *plant.state_schema(),
            *({"name": f"{row['name']}_integral", "unit": row["unit"], "low": -bound, "high": bound}
              for row, bound in zip(actuator_rows, integral_bound)),
            *({**row, "name": f"{row['name']}_previous"} for row in actuator_rows),
        ]
        self.state_names = tuple(row["name"] for row in rows)
        self.state_units = {row["name"]: row["unit"] for row in rows}
        self.state_bounds = {row["name"]: (row["low"], row["high"]) for row in rows}
        self.action_kinds = dict.fromkeys(self.action_names, "setpoint")

    def controller_config(self, controller, reward):
        if controller != "mpc":
            raise ValueError("setpoint mode already runs local PI loops; use mpc, hold, random or an RL policy")
        return {"discrete": True, **self.mpc_config}

    def observation_schema(self):
        rows = super().observation_schema()
        for row in rows[self.integral.start:self.actuator.stop]:
            row["kind"] = "controller"
        return rows

    def augmented_state(self, state, action):
        return np.concatenate((state, np.asarray(action) - self.bias, action))

    def initial_state(self):
        return self.augmented_state(self.plant.initial_state(), self.bias)

    def initial_setpoint(self, state, action, disturbances):
        return self.feedback(state, action, disturbances)

    def pid_reference(self, setpoint):
        return np.asarray(setpoint)

    def default_action(self):
        sp = self.initial_setpoint(self.plant.initial_state(), self.bias, self.default_disturbances())
        bounds = np.array(list(self.action_bounds.values()))
        return np.clip(sp, bounds[:, 0], bounds[:, 1])

    def default_setpoint_vector(self):
        return self.plant.default_setpoint_vector()

    def default_disturbances(self):
        return self.plant.default_disturbances()

    def outputs(self, state):
        return self.plant.outputs(state[self.physical])

    def measurement(self, state, disturbances=None):
        return {**self.plant.measurement(state[self.physical], disturbances), "x": list(state)}

    def tracking_steady_state_action(self, reference, disturbances=None):
        return None

    def dynamics(self, state, action, disturbances=None):
        raise NotImplementedError("setpoint control uses discrete model.transition(), not continuous dynamics")

    def safety_metadata(self):
        return self.plant.safety_metadata()

    def constraint_costs(self, state, disturbances):
        return self.plant.constraint_costs(state[self.physical], disturbances)

    def safety_margins(self, state, disturbances):
        return self.plant.safety_margins(state[self.physical], disturbances)

    def pid_action(self, state, setpoint, disturbances):
        measurement = self.feedback(state[self.physical], state[self.actuator], disturbances)
        return pid_step(
            measurement, self.pid_reference(setpoint), integral=state[self.integral], previous_measurement=None,
            kp=self.kp, ki=self.ki, kd=self.kd, bias=self.bias, dt=self.pid_dt,
            low=self.actuator_low, high=self.actuator_high,
        )

    def decision_reward(self, state, action, next_state, context):
        """Default to accumulated actuator rewards over the decision interval."""
        return context["reward"], context["reward_terms"]

    def transition(self, state, setpoint, *, disturbances, duration):
        """Predict the same PI and RK4 steps without mutating the live process."""
        result = np.asarray(state, dtype=float).copy()
        steps = duration / self.pid_dt
        if not float(steps).is_integer() or steps < 1:
            raise ValueError("prediction duration must be a positive multiple of the PID period")
        for _ in range(int(steps)):
            command, integral = self.pid_action(result, setpoint, disturbances)
            applied = apply_action_slew(self.plant, result[self.actuator], command).astype(np.float32)
            physical = integrate_process_state(self.plant, result[self.physical], applied, disturbances, duration=self.pid_dt)
            result = np.concatenate((physical, integral, applied))
        return result


@dataclass(frozen=True, kw_only=True)
class _SubstepEpisode(EpisodeSpec):
    """A decision-level case whose events or time limit fall between decisions."""

    pid_episode: EpisodeSpec

    def as_dict(self):
        return {**super().as_dict(), "pid_episode": self.pid_episode.as_dict()}


class SetpointEnv(ProcessControlEnv):
    """Hold each upper-level command while local PI loops advance the process."""

    def __init__(self, plant_env):
        self.plant_env = plant_env
        plant = plant_env.unwrapped
        model = plant.scenario.make_setpoint_model(plant.model, plant.control_dt)
        scenario = replace(
            plant.scenario, control_dt=plant.control_dt * model.pid_steps,
            controller_config=model.controller_config,
            benchmarks={name: replace(case, horizon=math.ceil(case.horizon / model.pid_steps))
                        for name, case in plant.scenario.benchmarks.items()},
        )
        episode = self._decision_episode(model, plant.episode)
        benchmark = None if plant.benchmark is None else scenario.benchmarks[plant.benchmark.id]
        super().__init__(model, plant.reward, scenario, episode, benchmark=benchmark, continuing=plant.continuing)
        self.runtime_config = {**plant.runtime_config, "control": "setpoint", "control_dt": self.control_dt,
                               "pid_control_dt": plant.control_dt}

    @staticmethod
    def _decision_episode(model, episode):
        state = model.augmented_state(episode.initial_state, episode.initial_action)
        sp = model.initial_setpoint(episode.initial_state, episode.initial_action, episode.disturbances)
        bounds = np.array(list(model.action_bounds.values()))
        horizon = math.ceil(episode.horizon / model.pid_steps)
        decision = replace(
            episode, initial_state=tuple(state), initial_action=tuple(np.clip(sp, bounds[:, 0], bounds[:, 1])),
            horizon=horizon,
            reference_schedule={math.ceil(k / model.pid_steps): v for k, v in episode.reference_schedule.items()
                                if math.ceil(k / model.pid_steps) < horizon},
            disturbance_schedule={math.ceil(k / model.pid_steps): v for k, v in episode.disturbance_schedule.items()
                                  if math.ceil(k / model.pid_steps) < horizon},
        )
        if any(tick % model.pid_steps for tick in
               (episode.horizon, *episode.reference_schedule, *episode.disturbance_schedule)):
            return _SubstepEpisode(**vars(decision), pid_episode=episode)
        return decision

    def _pid_episode(self, decision):
        model = self.model
        steps = model.pid_steps
        horizon = decision.horizon * steps
        reference = {i * steps: v for i, v in decision.reference_schedule.items()}
        disturbance = {i * steps: v for i, v in decision.disturbance_schedule.items()}
        if isinstance(decision, _SubstepEpisode):
            # Preserve exact PID times for fields the caller did not change.
            raw = decision.pid_episode
            original = self._decision_episode(model, raw)
            if decision.horizon == original.horizon:
                horizon = raw.horizon
            if decision.reference_schedule == original.reference_schedule:
                reference = {k: v for k, v in raw.reference_schedule.items() if k < horizon}
            if decision.disturbance_schedule == original.disturbance_schedule:
                disturbance = {k: v for k, v in raw.disturbance_schedule.items() if k < horizon}
        return EpisodeSpec(
            initial_state=decision.initial_state[model.physical],
            initial_action=decision.initial_state[model.actuator],
            reference=decision.reference, horizon=horizon, disturbances=decision.disturbances,
            reference_schedule=reference, disturbance_schedule=disturbance,
            terminal_at_horizon=decision.terminal_at_horizon,
        )

    def policy_interface(self):
        return {**super().policy_interface(), "adapter": "pid_setpoint",
                "pid_control_dt": self.model.pid_dt, "pid_steps": self.model.pid_steps,
                "pid_kp": self.model.kp.tolist(), "pid_ki": self.model.ki.tolist()}

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        decision = None
        supplied = options.get("episode") if isinstance(options, Mapping) else None
        if isinstance(supplied, Mapping):
            if "pid_episode" in supplied:
                pid = EpisodeSpec.from_dict(supplied["pid_episode"])
                validate_episode(self.model.plant, pid)
                supplied = _SubstepEpisode.from_dict({**supplied, "pid_episode": pid})
            else:
                supplied = EpisodeSpec.from_dict(supplied)
            options = {**options, "episode": supplied}
        if isinstance(supplied, EpisodeSpec) and (
            isinstance(supplied, _SubstepEpisode) or len(supplied.initial_state) != self.model.physical.stop
        ):
            decision = validate_episode(self.model, supplied)
            options = {**options, "episode": self._pid_episode(decision)}
        _, info = self.plant_env.reset(seed=seed, options=options)
        plant = self.plant_env.unwrapped
        self.episode = self._decision_episode(self.model, plant.episode)
        if decision is not None:
            self.episode = replace(self.episode, initial_state=decision.initial_state, initial_action=decision.initial_action)
        self.episode_steps = self.episode.horizon
        self._state = np.asarray(self.episode.initial_state)
        self._step_index = 0
        self._reward_state = {}
        self._previous_applied_action = np.asarray(self.episode.initial_action, dtype=np.float32)
        self.episode_parameters = dict(plant.episode_parameters)
        self.episode_family = plant.episode_family
        self._needs_reset = False
        self.runtime_variation = dict(plant.runtime_variation)
        self._sync_plant()
        info = self._setpoint_info(info, action=None)
        info["episode_spec"] = self.episode.as_dict()
        return self._observation(), info

    def _sync_plant(self):
        plant = self.plant_env.unwrapped
        self._reference_state = plant.y_sp
        self.disturbances = dict(plant.disturbances)

    def _setpoint_info(self, info, *, action):
        return {**info, "step_index": self._step_index, "true_state": self.state,
                "actuator_command": info["commanded_action"], "applied_actuator_action": info["applied_action"],
                "commanded_action": action, "channel_action": action, "applied_action": action,
                "previous_applied_action": self._previous_applied_action.copy(),
                "runtime_variation": dict(self.runtime_variation),
                "transition_step_index": None if action is None else self._step_index - 1}

    def step(self, action):
        setpoint = self._validate_action(action)
        previous_state = self.state
        total_reward, power_sum, reward_terms, margins = 0.0, 0.0, {}, {}
        samples = []
        transition_reference = self.y_sp
        transition_disturbance = dict(self.disturbances)
        for _ in range(self.model.pid_steps):
            command, integral = self.model.pid_action(self._state, setpoint, self.disturbances)
            observation, reward, terminated, truncated, info = self.plant_env.step(command)
            samples.append({"time": info["physical_time"], "observation": observation,
                            "disturbance": info["disturbance"], "true_state": info["true_state"]})
            self._state = np.concatenate((info["true_state"], integral, info["applied_action"]))
            total_reward += reward
            power_sum += info["energy_kw"]
            for name, value in info["reward_terms"].items():
                reward_terms[name] = reward_terms.get(name, 0.0) + value
            for name, value in info["safety_margins"].items():
                margins[name] = min(margins.get(name, value), value)
            self._sync_plant()
            if terminated or truncated:
                break
        total_reward, reward_terms = self.model.decision_reward(
            previous_state, setpoint, self.state,
            {"model": self.model, "physical_time": self._step_index * self.control_dt,
             "control_dt": len(samples) * self.model.pid_dt, "previous_applied_action": self._previous_applied_action,
             "pid_samples": samples, "reward_state": self._reward_state,
             "reward": total_reward, "reward_terms": reward_terms},
        )
        if not math.isfinite(total_reward):
            raise FloatingPointError("decision reward produced a non-finite value")
        self._step_index += 1
        info = self._setpoint_info(info, action=setpoint.copy())
        info.update(energy_kw=power_sum / len(samples), reward_terms=reward_terms,
                    pid_samples=samples,
                    safety_margins=margins, minimum_safety_margin=min(margins.values()),
                    transition_reference=transition_reference, transition_disturbance=transition_disturbance)
        self._previous_applied_action = setpoint.copy()
        return self._observation(), total_reward, terminated, truncated, info

    def set_disturbances(self, disturbances):
        self.plant_env.unwrapped.set_disturbances(disturbances)
        self._sync_plant()
        self.runtime_config["disturbance_overrides"] = dict(self.plant_env.unwrapped._disturbance_overrides)

    def set_parameters(self, parameters):
        self.plant_env.set_parameters(parameters)
        plant = self.plant_env.unwrapped
        self.model = plant.scenario.make_setpoint_model(plant.model, plant.control_dt)
        self.default_episode = self._decision_episode(self.model, plant.default_episode)
        self.runtime_config["parameters"] = dict(plant.model.resolved_parameters)
        self._needs_reset = True

    def close(self):
        self.plant_env.close()


def make_setpoint_env(scenario, **kwargs):
    if scenario.make_setpoint_model is None:
        raise ValueError(f"{scenario.id} does not provide setpoint control")
    steps = scenario.make_setpoint_model.pid_steps
    noise = resolve_noise_option(kwargs.pop("noise"))
    delay = resolve_delay_option(kwargs.pop("delay"))
    if kwargs["benchmark"] is not None and any(value is not None for value in (noise, delay)):
        raise ValueError("benchmark cannot be combined with noise or delay")
    # Explicit schedules use upper decision indices; plant events use PID ticks.
    schedule = kwargs["disturbance_schedule"]
    if schedule is not None:
        if any(isinstance(step, bool) or int(step) != step for step in schedule):
            raise ValueError("schedule keys must be integers")
        kwargs["disturbance_schedule"] = {step * steps: values for step, values in schedule.items()}
    base = SetpointEnv(make_env(scenario, **kwargs))
    base.runtime_config.update(noise=noise, delay=delay,
                               disturbance_schedule=None if schedule is None else {str(k): dict(v) for k, v in schedule.items()})
    env = base
    if delay is not None:
        env = ActionChannelWrapper(env, delay=delay, fault=None)
    if delay is not None or noise is not None:
        env = ObservationChannelWrapper(env, delay=delay, noise=noise)
    return env
