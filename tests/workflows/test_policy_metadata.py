from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import pytest

import aiogym
from aiogym.workflows._metadata import policy_metadata_for_environment


@pytest.fixture
def environments():
    with ExitStack() as stack:
        yield {
            scenario: stack.enter_context(
                aiogym.make_env(scenario)
            )
            for scenario in ("heater", "hvac", "cstr", "three_tank")
        }


def _policy(metadata):
    return aiogym.FunctionPolicy(
        lambda observation, context: np.zeros(4, dtype=np.float32), metadata=metadata,
    )


def _declarations(environments):
    return {scenario: aiogym.environment_metadata(env) for scenario, env in environments.items()}


def test_one_policy_declares_multiple_environments(environments):
    declarations = _declarations(environments)
    policy = _policy({"environments": declarations})
    for env in environments.values():
        metadata = policy_metadata_for_environment(policy, env)
        assert metadata["declared_environment_check"] == "matched"
        assert metadata["environments"] == declarations


@pytest.mark.parametrize("legacy_field", ["reward", "policy_interface"])
def test_shared_policy_rejects_incompatible_interface_or_reward(environments, legacy_field):
    declarations = _declarations(environments)
    heater = declarations["heater"]
    if legacy_field == "reward":
        heater["reward"] = "different_reward"
    else:
        heater["policy_interface"]["version"] = "different_interface"
    policy = _policy({"environments": declarations})
    with pytest.raises(ValueError, match=f"{legacy_field} is incompatible"):
        policy_metadata_for_environment(policy, environments["heater"])


def test_shared_policy_rejects_undeclared_scenario(environments):
    declarations = _declarations(environments)
    declarations.pop("cstr")
    policy = _policy({"environments": declarations})
    with pytest.raises(ValueError, match="does not declare scenario 'cstr'"):
        policy_metadata_for_environment(policy, environments["cstr"])


def test_shared_policy_rejects_conflicting_declarations(environments):
    policy = _policy({
        "environment": aiogym.environment_metadata(environments["heater"]),
        "environments": _declarations(environments),
    })
    with pytest.raises(ValueError, match="environment or environments, not both"):
        policy_metadata_for_environment(policy, environments["heater"])


@pytest.mark.parametrize("declarations", [None, [], {}])
def test_shared_policy_requires_nonempty_environment_mapping(environments, declarations):
    policy = _policy({"environments": declarations})
    with pytest.raises(ValueError, match="non-empty scenario mapping"):
        policy_metadata_for_environment(policy, environments["heater"])


def test_single_environment_policy_keeps_strict_compatibility(environments):
    policy = _policy({"environment": aiogym.environment_metadata(environments["heater"])})
    assert policy_metadata_for_environment(policy, environments["heater"])[
        "declared_environment_check"
    ] == "matched"
    with pytest.raises(ValueError, match="scenario is incompatible"):
        policy_metadata_for_environment(policy, environments["hvac"])


def test_policy_without_declaration_keeps_existing_behavior(environments):
    metadata = policy_metadata_for_environment(_policy({}), environments["heater"])
    assert metadata["declared_environment_check"] == "not_provided"
