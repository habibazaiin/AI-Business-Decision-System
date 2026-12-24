import pytest
from pydantic import ValidationError

from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentError, AgentOutput, Finding, Recommendation
from app.contracts.response_contracts import DepartmentSummary, FinalResponse
from app.contracts.supervisor_schemas import BusinessRequest, Task, TaskPlan


def test_agent_input_defaults_and_time_period():
    inp = AgentInput(
        request_id="req-1",
        task_id="T1",
        task_type="revenue_analysis",
        task_description="Analyze Q4 revenue.",
        user_request="How is Q4 revenue?",
        objective="Assess revenue.",
    )
    assert inp.time_period is None
    assert inp.context == {}
    assert inp.data_references == []
    assert inp.constraints == {}
    assert inp.agent_name == ""

    inp_with_period = inp.model_copy(update={"time_period": "Q4 2026"})
    assert inp_with_period.time_period == "Q4 2026"


def test_agent_output_valid_and_invalid_status():
    output = AgentOutput(
        request_id="req-1",
        task_id="T1",
        agent_name="FinanceAgent",
        status="completed",
        summary="Strong margins.",
        findings=[Finding(title="Margin", description="High", evidence=["22%"])],
        recommendations=[
            Recommendation(action="Scale SKU", reason="High ROI", priority="high")
        ],
        errors=[AgentError(code="WARN", message="Minor note")],
    )
    assert output.findings[0].evidence == ["22%"]
    assert output.recommendations[0].priority == "high"

    with pytest.raises(ValidationError):
        AgentOutput(
            request_id="req-1",
            task_id="T1",
            agent_name="FinanceAgent",
            status="success",
            summary="Invalid status",
        )


def test_business_request_task_and_task_plan():
    req = BusinessRequest(
        user_query="Forecast next quarter sales.",
        objective="Predict demand.",
        requires_prediction=True,
        forecast_targets=["sales"],
        forecast_frequency="monthly",
    )
    assert req.constraints == {}
    assert req.decision_variables == []

    task = Task(
        task_id="T1",
        description="Analyze sales.",
        required_capability="sales_performance_analysis",
    )
    assert task.assigned_agent is None
    assert task.status == "pending"

    plan = TaskPlan(tasks=[task])
    assert len(plan.tasks) == 1

    with pytest.raises(ValidationError):
        Task(
            task_id="T2",
            description="Invalid status task.",
            required_capability="sales_performance_analysis",
            status="done",
        )


def test_response_contracts_include_task_id_and_executive_summary():
    dept = DepartmentSummary(
        agent_name="MarketingAgent",
        task_id="T2",
        status="completed",
        summary="ROAS reached 3.8x.",
    )
    resp = FinalResponse(
        request_id="req-1",
        workflow_status="completed",
        overview="Department results: 1 | Completed: 1",
        executive_summary="Workflow Status: COMPLETED",
        department_summaries=[dept],
    )
    assert resp.department_summaries[0].task_id == "T2"
    assert "COMPLETED" in resp.executive_summary
