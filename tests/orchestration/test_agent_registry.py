import pytest

from app.orchestration.agent_capability_registry import AGENT_REGISTRY
from app.orchestration.agent_executor_registry import (
    AGENT_EXECUTORS,
    get_agent_executor,
    get_implemented_agents,
)


def test_every_executor_has_registered_capabilities():
    """Every implemented agent must have registered capabilities."""

    unregistered_agents = (
        set(AGENT_EXECUTORS.keys())
        - set(AGENT_REGISTRY.keys())
    )

    assert not unregistered_agents, (
        f"Executors without registered capabilities: {unregistered_agents}"
    )


def test_marketing_and_finance_agents_have_executors():
    """MarketingAgent and FinanceAgent must have real registered executors."""

    assert "MarketingAgent" in AGENT_EXECUTORS
    assert "FinanceAgent" in AGENT_EXECUTORS


def test_unimplemented_agents_have_no_executors():
    """Agents not implemented yet must not use placeholder executors."""

    unimplemented_agents = {
        "SalesAgent",
        "InventoryAgent",
    }

    assert not (
        unimplemented_agents & set(AGENT_EXECUTORS.keys())
    )


def test_get_implemented_agents_matches_executors():
    assert get_implemented_agents() == {"MarketingAgent", "FinanceAgent"}


def test_get_agent_executor_returns_callable_for_implemented_agents():
    assert callable(get_agent_executor("MarketingAgent"))
    assert callable(get_agent_executor("FinanceAgent"))


def test_get_agent_executor_raises_for_unimplemented_or_unknown_agent():
    with pytest.raises(ValueError, match="No executor registered"):
        get_agent_executor("SalesAgent")

    with pytest.raises(ValueError, match="No executor registered"):
        get_agent_executor("InventoryAgent")

    with pytest.raises(ValueError, match="No executor registered"):
        get_agent_executor("UnknownAgent")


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
            assert isinstance(capability, str)
            assert capability.strip()
