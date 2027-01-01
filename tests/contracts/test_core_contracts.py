import pytest
from pydantic import ValidationError

from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentError, AgentOutput, Finding, Recommendation
from app.contracts.optimization_contracts import Scenario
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
        user_query="Optimize next quarter budget allocation.",
        objective="Maximize profit.",
        requires_optimization=True,
    )
    assert req.constraints == {}
    assert req.decision_variables == []
    assert not hasattr(req, "requires_prediction")
    assert not hasattr(req, "forecast_targets")
    assert not hasattr(req, "forecast_frequency")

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


def test_scenario_solver_status_inference_and_validation():
    feasible_scn = Scenario(
        scenario_id="SCN-1",
        name="Balanced",
        description="Balanced allocation.",
        feasible=True,
    )
    assert feasible_scn.solver_status == "feasible"

    infeasible_scn = Scenario(
        scenario_id="SCN-2",
        name="Growth",
        description="Over budget.",
        feasible=False,
    )
    assert infeasible_scn.solver_status == "infeasible"

    optimal_scn = Scenario(
        scenario_id="SCN-3",
        name="Cost Efficiency",
        description="Optimal solution.",
        feasible=True,
        solver_status="optimal",
    )
    assert optimal_scn.solver_status == "optimal"

    unbounded_scn = Scenario(
        scenario_id="SCN-4",
        name="Unbounded",
        description="Missing upper bound.",
        feasible=False,
        solver_status="unbounded",
    )
    assert unbounded_scn.solver_status == "unbounded"

    error_scn = Scenario(
        scenario_id="SCN-5",
        name="Error",
        description="Solver error.",
        feasible=False,
        solver_status="error",
    )
    assert error_scn.solver_status == "error"

    with pytest.raises(ValidationError):
        Scenario(
            scenario_id="SCN-BAD-1",
            name="Bad",
            description="Inconsistent.",
            feasible=True,
            solver_status="infeasible",
        )

    with pytest.raises(ValidationError):
        Scenario(
            scenario_id="SCN-BAD-2",
            name="Bad",
            description="Inconsistent.",
            feasible=True,
            solver_status="unbounded",
        )

    with pytest.raises(ValidationError):
        Scenario(
            scenario_id="SCN-BAD-3",
            name="Bad",
            description="Inconsistent.",
            feasible=False,
            solver_status="optimal",
        )
