import pytest

from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentOutput
from app.orchestration import agent_executor_registry as registry
from app.orchestration.agent_capability_registry import AGENT_REGISTRY
from app.orchestration.agent_executor_registry import (
    AGENT_EXECUTORS,
    execute_inventory_agent,
    execute_marketing_agent,
    execute_sales_agent,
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


def test_all_four_department_agents_have_executors():
    """All four department agents must have real executors."""

    assert "MarketingAgent" in AGENT_EXECUTORS
    assert "FinanceAgent" in AGENT_EXECUTORS
    assert "InventoryAgent" in AGENT_EXECUTORS
    assert "SalesAgent" in AGENT_EXECUTORS


def test_all_registered_agents_have_executors():
    """Every agent registered in AGENT_REGISTRY now has a real executor."""

    assert set(AGENT_EXECUTORS.keys()) == set(AGENT_REGISTRY.keys())


def test_get_implemented_agents_matches_executors():
    assert get_implemented_agents() == {
        "MarketingAgent",
        "FinanceAgent",
        "InventoryAgent",
        "SalesAgent",
    }


def test_get_agent_executor_returns_callable_for_implemented_agents():
    assert callable(get_agent_executor("MarketingAgent"))
    assert callable(get_agent_executor("FinanceAgent"))
    assert callable(get_agent_executor("InventoryAgent"))
    assert callable(get_agent_executor("SalesAgent"))


def test_get_agent_executor_raises_for_unknown_agent():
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


def test_execute_sales_agent_normalizes_name_parses_period_and_isolates_keywords(monkeypatch):
    captured = []

    class FakeSalesAgent:
        def run(self, agent_input):
            captured.append(agent_input)
            return AgentOutput(
                request_id=agent_input.request_id,
                task_id=agent_input.task_id,
                agent_name="sales_agent",
                status="completed",
                summary="Sales analyzed.",
            )

    monkeypatch.setattr(
        registry,
        "_get_sales_agent",
        lambda: FakeSalesAgent(),
    )

    # Case 1: Quarter string time_period + cross-department keywords in user_request
    inp_q4 = AgentInput(
        request_id="req-sales-1",
        task_id="S1",
        task_type="sales_performance_analysis",
        task_description="Analyze Q4 sales KPIs.",
        user_request="Compare marketing channels and forecast profit along with sales",
        objective="Full review",
        time_period="Q4 2026",
        agent_name="SalesAgent",
    )
    out_q4 = execute_sales_agent(inp_q4)
    assert out_q4.agent_name == "SalesAgent"
    assert out_q4.status == "completed"
    assert captured[0].context["start_date"] == "2026-10-01"
    assert captured[0].context["end_date"] == "2026-12-31"
    assert captured[0].user_request == "sales performance"
    assert captured[0].task_description == "sales performance"
    # Original AgentInput must not be mutated
    assert inp_q4.context == {}
    assert "Compare marketing" in inp_q4.user_request

    # Case 2: ISO date range string + revenue_trend_analysis avoids "month" collision
    inp_range = AgentInput(
        request_id="req-sales-2",
        task_id="S2",
        task_type="revenue_trend_analysis",
        task_description="Show monthly revenue trend and compare vs forecast.",
        user_request="Show monthly revenue trend and compare marketing spend",
        objective="Trend check",
        time_period="2026-10-01 to 2026-12-31",
        agent_name="SalesAgent",
    )
    out_range = execute_sales_agent(inp_range)
    assert out_range.agent_name == "SalesAgent"
    assert captured[1].context["start_date"] == "2026-10-01"
    assert captured[1].context["end_date"] == "2026-12-31"
    assert captured[1].user_request == "daily revenue trend"
    assert "month" not in captured[1].user_request


def test_execute_marketing_agent_isolates_user_request(monkeypatch):
    captured = {}

    class FakeMarketingAgent:
        def run(self, agent_input):
            captured["user_request"] = agent_input.user_request
            return AgentOutput(
                request_id=agent_input.request_id,
                task_id=agent_input.task_id,
                agent_name="MarketingAgent",
                status="completed",
                summary="Channels compared.",
            )

    monkeypatch.setattr(
        registry,
        "_get_marketing_agent",
        lambda: FakeMarketingAgent(),
    )

    inp = AgentInput(
        request_id="req-mkt-1",
        task_id="M1",
        task_type="channel_performance_comparison",
        task_description="Compare Q3 2017 marketing channel ROAS.",
        user_request="Analyze finance profit, inventory capacity, and marketing ROAS.",
        objective="Full review",
        agent_name="MarketingAgent",
    )

    out = execute_marketing_agent(inp)
    assert out.status == "completed"
    assert captured["user_request"] == "Compare Q3 2017 marketing channel ROAS."
    assert "finance profit" in inp.user_request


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
