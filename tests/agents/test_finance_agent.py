import pytest
from app.contracts.agent_input import AgentInput
from app.agents.finance.agent import FinanceAgent


ALL_CAPABILITIES = [
    "revenue_analysis",
    "cost_analysis",
    "profit_margin_calculation",
    "budget_monitoring",
    "expense_analysis",
    "product_profitability_analysis",
    "financial_performance_comparison",
    "financial_feasibility_assessment",
]


@pytest.mark.parametrize("capability", ALL_CAPABILITIES)
def test_finance_agent_all_capabilities(capability):
    agent = FinanceAgent()
    agent_input = AgentInput(
        request_id="REQ_TEST",
        task_id=f"TASK_{capability}",
        task_type=capability,
        user_request=f"Run {capability}",
        objective="Evaluate financial performance",
        constraints={"budget": 100000},
    )

    output = agent.run(agent_input)

    assert output.status == "completed"
    assert output.agent_name == "FinanceAgent"
    assert output.request_id == "REQ_TEST"
    assert output.summary != ""
    assert len(output.metrics) > 0
    assert output.errors == []


def test_finance_agent_unsupported_capability():
    agent = FinanceAgent()
    agent_input = AgentInput(
        request_id="REQ_ERR",
        task_id="TASK_ERR",
        task_type="unknown_capability",
        user_request="Do something invalid",
        objective="Test error handling",
    )

    output = agent.run(agent_input)

    assert output.status == "failed"
    assert len(output.errors) == 1
    assert output.errors[0].code == "UNSUPPORTED_CAPABILITY"


def test_finance_agent_date_filtering():
    agent = FinanceAgent()
    agent_input = AgentInput(
        request_id="REQ_DATE",
        task_id="TASK_DATE",
        task_type="revenue_analysis",
        user_request="Check September revenue",
        objective="Evaluate September sales",
        context={"start_date": "2026-09-01", "end_date": "2026-09-30"},
    )

    output = agent.run(agent_input)

    assert output.status == "completed"
    assert list(output.metrics["monthly_revenue"].keys()) == ["2026-09"]