
import pytest

from app.orchestration.agent_capability_registry import AGENT_REGISTRY
from app.orchestration.agent_executor_registry import AGENT_EXECUTORS


def test_every_registered_agent_has_an_executor():
    """Every agent in the capability registry must have an executor."""

    missing_executors = (
        set(AGENT_REGISTRY.keys())
        - set(AGENT_EXECUTORS.keys())
    )

    assert not missing_executors, (
        f"Agents without registered executors: {missing_executors}"
    )


def test_capabilities_are_unique_across_agents():
    """A capability must not be assigned to multiple agents."""

    capability_owners = {}

    for agent_name, agent_info in AGENT_REGISTRY.items():

        for capability in agent_info["capabilities"]:

            if capability in capability_owners:
                pytest.fail(
                    f"Duplicate capability '{capability}' "
                    f"assigned to both "
                    f"'{capability_owners[capability]}' "
                    f"and '{agent_name}'."
                )

            capability_owners[capability] = agent_name


def test_every_capability_is_a_non_empty_string():
    """Every capability must be a non-empty string."""

    for agent_name, agent_info in AGENT_REGISTRY.items():

        for capability in agent_info["capabilities"]:

            assert isinstance(capability, str), (
                f"Invalid capability type for {agent_name}: "
                f"{capability}"
            )

            assert capability.strip(), (
                f"Empty capability found in {agent_name}."
            )
