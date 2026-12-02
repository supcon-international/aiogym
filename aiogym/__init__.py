"""Small public API for AIO-Gym 0.34.0."""

from __future__ import annotations


__version__ = "0.34.0"

from .core.contracts import Policy, Scenario
from .controllers.base import make_controller
from .controllers.policies import FunctionPolicy
from .rl.algorithms import list_algorithms
from .workflows import (
    DatasetReader, collect, evaluate, load_policy,
    plot_training_curve, train,
)
from .workflows._metadata import environment_metadata
from ._catalog import (
    get_scenario as _get_scenario, list_scenarios, list_parameters,
    list_variables as _list_variables,
)


def list_rewards(scenario: str | Scenario):
    from .core.information import reward_information

    return reward_information(_get_scenario(scenario))


def list_benchmarks(scenario: str | Scenario):
    from .core.information import benchmark_information

    return benchmark_information(_get_scenario(scenario))


def list_states(scenario: str | Scenario):
    """List physical state definitions, keyed by their canonical names."""

    return _list_variables(scenario=scenario, category="state")


def list_actions(scenario: str | Scenario):
    """List action definitions and physical interpretations."""

    return _list_variables(scenario=scenario, category="action")


def list_observations(scenario: str | Scenario):
    """List observation definitions, sources and normalization rules."""

    return _list_variables(scenario=scenario, category="observation")


def list_outputs(scenario: str | Scenario):
    """List controlled output definitions."""

    return _list_variables(scenario=scenario, category="output")


def list_safety_rules(scenario: str | Scenario):
    """List documented safety conditions and effects; None means not provided."""
    from .core.information import safety_information

    model = _get_scenario(scenario).make_model(None)
    return safety_information(model)


def list_info(scenario: str | Scenario, *, parameters=None, reward=None, benchmark=None, control=None):
    """List a complete configuration template without resetting or running an episode."""
    env = make_env(scenario, parameters=parameters, reward=reward, benchmark=benchmark, control=control)
    try:
        return env.describe()
    finally:
        env.close()


def make_env(
    scenario: str | Scenario,
    *,
    reward=None,
    parameters=None,
    initial_state=None,
    benchmark=None,
    randomize=False,
    boundary_probability=0.0,
    disturbance=False,
    disturbance_schedule=None,
    noise=False,
    delay=False,
    fault=False,
    control=None,
    continuing=False,
    case=None,
):
    """Create a scenario environment using its default control mode unless specified."""
    from .core.env import make_env as implementation

    definition = _get_scenario(scenario)
    options = dict(reward=reward, parameters=parameters, initial_state=initial_state,
                   benchmark=benchmark, randomize=randomize, boundary_probability=boundary_probability,
                   disturbance=disturbance, disturbance_schedule=disturbance_schedule,
                   noise=noise, delay=delay, fault=fault, continuing=continuing)
    if definition.make_environment is not None:
        return definition.make_environment(definition, case=case, control=control, **options)
    if case is not None:
        raise ValueError(f"{definition.id} does not accept a historical case")
    control = "direct" if control is None else control
    if control not in {"direct", "setpoint"}:
        raise ValueError("control must be 'direct' or 'setpoint'")
    if control == "setpoint":
        from .core.setpoint import make_setpoint_env as implementation
    return implementation(definition, **options)


__all__ = [
    "__version__",
    "DatasetReader",
    "FunctionPolicy",
    "Policy",
    "Scenario",
    "collect",
    "environment_metadata",
    "evaluate",
    "list_algorithms",
    "list_actions",
    "list_info",
    "list_observations",
    "list_outputs",
    "list_safety_rules",
    "list_scenarios",
    "list_states",
    "list_benchmarks",
    "list_parameters",
    "list_rewards",
    "load_policy",
    "make_controller",
    "make_env",
    "plot_training_curve",
    "train",
]
