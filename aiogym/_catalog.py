"""Resolve built-in names, explicit experimental names, or Scenario definitions."""

from __future__ import annotations

from .core.contracts import Scenario
from .core._information_display import InformationRows
from .core.information import parameter_information, variable_information

from .scenarios import BUILTIN_SCENARIOS


def get_scenario(scenario: str | Scenario) -> Scenario:
    if isinstance(scenario, Scenario):
        return scenario
    if not isinstance(scenario, str):
        raise TypeError(
            "scenario must be a built-in name, experimental/... name, or Scenario"
        )

    if scenario == "experimental/cascade":
        from experiments.cascade.scenario import SCENARIO

        return SCENARIO
    if scenario.startswith("experimental/"):
        raise KeyError(
            f"unknown experimental scenario {scenario!r}; available: "
            "experimental/cascade"
        )

    try:
        return BUILTIN_SCENARIOS[scenario]
    except KeyError as error:
        available = ", ".join(list_scenarios())
        raise KeyError(
            f"unknown scenario {scenario!r}; available: {available}"
        ) from error


def list_scenarios() -> tuple[str, ...]:
    return tuple(sorted(BUILTIN_SCENARIOS))


def list_parameters(scenario: str | Scenario) -> tuple[dict[str, object], ...]:
    model = get_scenario(scenario).make_model(None)
    return InformationRows(
        {"name": name, **row, "default": row["value"]}
        for name, row in parameter_information(model).items()
    )


def list_variables(*, scenario: str | Scenario, category: str):
    model = get_scenario(scenario).make_model(None)
    return variable_information(model, category)


__all__ = [
    "get_scenario",
    "list_scenarios",
    "list_parameters",
    "list_variables",
]
