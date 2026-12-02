"""Environment-oriented controller construction for the core workflows."""
from __future__ import annotations

from collections.abc import Mapping

from aiogym.core.contracts import Policy
from .mpc import FixedSetpointMPCPolicy
from .pid import PIDPolicy, resolve_pid_config
from .policies import FunctionPolicy, HoldPolicy, RandomPolicy


_CONTROLLERS = {
    "hold": HoldPolicy, "mpc": FixedSetpointMPCPolicy, "pid": PIDPolicy, "random": RandomPolicy,
}
CONTROLLER_IDS = tuple(_CONTROLLERS)


def resolve_policy(policy, *, env):
    """Resolve a controller name, Policy, or observation-only action function."""
    if isinstance(policy, str):
        return make_controller(policy, env=env)
    if callable(policy) and not isinstance(policy, Policy):
        return FunctionPolicy(lambda observation, context: policy(observation))
    return policy


def make_controller(
    controller_id: str,
    *,
    env,
    config: Mapping | None = None,
):
    key = str(controller_id).lower()
    if key not in _CONTROLLERS:
        raise ValueError(f"unsupported core controller {controller_id!r}")
    base_env = env.unwrapped
    options = {} if config is None else config
    if key in {"pid", "mpc"}:
        scenario = base_env.scenario
        if scenario.controller_config is None:
            raise ValueError(f"scenario {scenario.id!r} has no controller config")
        defaults = scenario.controller_config(key, base_env.reward.id)
        if key == "pid":
            options = resolve_pid_config(base_env, defaults, options)
        else:
            options = {**defaults, **options}
    return _CONTROLLERS[key](env if key == "random" else base_env, **options)


__all__ = ["CONTROLLER_IDS", "make_controller"]
