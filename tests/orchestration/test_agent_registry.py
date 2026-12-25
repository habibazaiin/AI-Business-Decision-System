import pytest

from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentOutput
from app.orchestration import agent_executor_registry as registry
from app.orchestration.agent_capability_registry import AGENT_REGISTRY
from app.orchestration.agent_executor_registry import (
    AGENT_EXECUTORS,
    execute_inventory_agent,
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


def test_marketing_finance_and_inventory_agents_have_executors():
    """MarketingAgent, FinanceAgent, and InventoryAgent must have real executors."""

    assert "MarketingAgent" in AGENT_EXECUTORS
    assert "FinanceAgent" in AGENT_EXECUTORS
    assert "InventoryAgent" in AGENT_EXECUTORS


def test_unimplemented_agents_have_no_executors():
    """Agents not implemented yet must not use placeholder executors."""

    unimplemented_agents = {
        "SalesAgent",
    }

    assert not (
        unimplemented_agents & set(AGENT_EXECUTORS.keys())
    )


def test_get_implemented_agents_matches_executors():
    assert get_implemented_agents() == {
        "MarketingAgent",
        "FinanceAgent",
        "InventoryAgent",
    }


def test_get_agent_executor_returns_callable_for_implemented_agents():
    assert callable(get_agent_executor("MarketingAgent"))
    assert callable(get_agent_executor("FinanceAgent"))
    assert callable(get_agent_executor("InventoryAgent"))


def test_get_agent_executor_raises_for_unimplemented_or_unknown_agent():
    with pytest.raises(ValueError, match="No executor registered"):
        get_agent_executor("SalesAgent")

    with pytest.raises(ValueError, match="No executor registered"):
        get_agent_executor("UnknownAgent")


def test_execute_inventory_agent_normalizes_agent_name(monkeypatch):
    class FakeInventoryAgent:
        def run(self, agent_input):
            return AgentOutput(
                request_id=agent_input.request_id,
                task_id=agent_input.task_id,
                agent_name="inventory_agent",
                status="completed",
                summary="Warehouse capacity analyzed.",
            )

    monkeypatch.setattr(
        registry,
        "_get_inventory_agent",
        lambda: FakeInventoryAgent(),
    )

    inp = AgentInput(
        request_id="req-inv-1",
        task_id="I1",
        task_type="warehouse_capacity_analysis",
        task_description="Check warehouse utilization.",
        user_request="Check warehouse capacity.",
        objective="Review warehouse capacity.",
        agent_name="InventoryAgent",
    )

    out = execute_inventory_agent(inp)
    assert out.agent_name == "InventoryAgent"
    assert out.status == "completed"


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
