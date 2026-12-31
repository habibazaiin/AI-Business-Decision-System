
import pytest
from unittest.mock import MagicMock

from app.contracts.supervisor_schemas import (
    BusinessRequest,
    Task,
    TaskPlan,
)

from app.orchestration.task_planner import create_execution_plan
from app.orchestration.agent_capability_registry import AGENT_REGISTRY


@pytest.fixture
def business_request():
    return BusinessRequest(
        user_query="Analyze sales and inventory performance",
        objective="Improve business performance",
    )


def create_task(
    task_id,
    capability,
    dependencies=None,
    assigned_agent=None,
    status="pending",
):
    return Task(
        task_id=task_id,
        description=f"Test task {task_id}",
        required_capability=capability,
        assigned_agent=assigned_agent,
        dependencies=dependencies or [],
        status=status,
    )


def create_mock_llm(tasks):
    llm = MagicMock()
    structured_llm = MagicMock()

    structured_llm.invoke.return_value = TaskPlan(tasks=tasks)
    llm.with_structured_output.return_value = structured_llm

    return llm


def test_independent_tasks_have_no_dependencies(business_request):
    tasks = [
        create_task("task_1", "sales_performance_analysis"),
        create_task("task_2", "stock_level_monitoring"),
    ]

    llm = create_mock_llm(tasks)

    result = create_execution_plan(llm, business_request)

    assert len(result) == 2
    assert all(task.dependencies == [] for task in result)


def test_valid_task_dependencies_are_accepted(business_request):
    tasks = [
        create_task("task_1", "sales_performance_analysis"),
        create_task("task_2", "stock_level_monitoring"),
        create_task(
            "task_3",
            "replenishment_requirement_analysis",
            dependencies=["task_1", "task_2"],
        ),
    ]

    llm = create_mock_llm(tasks)

    result = create_execution_plan(llm, business_request)

    assert len(result) == 3
    assert result[2].dependencies == ["task_1", "task_2"]


def test_unknown_capability_is_rejected(business_request):
    tasks = [
        create_task("task_1", "unknown_business_capability"),
    ]

    llm = create_mock_llm(tasks)

    with pytest.raises(ValueError, match="Unknown capability"):
        create_execution_plan(llm, business_request)


def test_prediction_and_optimization_are_not_department_tasks(
    business_request,
):
    tasks = [
        create_task("task_1", "sales_performance_analysis"),
        create_task("task_2", "stock_level_monitoring"),
    ]

    llm = create_mock_llm(tasks)

    result = create_execution_plan(llm, business_request)

    allowed_capabilities = {
        capability
        for agent_info in AGENT_REGISTRY.values()
        for capability in agent_info["capabilities"]
    }

    for task in result:
        assert task.required_capability in allowed_capabilities

    assert all(
        "prediction" not in task.required_capability.lower()
        and "optimization" not in task.required_capability.lower()
        for task in result
    )


# Dependency validation tests


def test_duplicate_task_ids_are_rejected(business_request):
    tasks = [
        create_task("task_1", "sales_performance_analysis"),
        create_task("task_1", "stock_level_monitoring"),
    ]

    llm = create_mock_llm(tasks)

    with pytest.raises(ValueError):
        create_execution_plan(llm, business_request)


def test_duplicate_dependencies_are_rejected(business_request):
    tasks = [
        create_task("task_1", "sales_performance_analysis"),
        create_task(
            "task_2",
            "stock_level_monitoring",
            dependencies=["task_1", "task_1"],
        ),
    ]

    llm = create_mock_llm(tasks)

    with pytest.raises(ValueError):
        create_execution_plan(llm, business_request)


def test_unknown_dependency_is_rejected(business_request):
    tasks = [
        create_task(
            "task_1",
            "sales_performance_analysis",
            dependencies=["unknown_task"],
        ),
    ]

    llm = create_mock_llm(tasks)

    with pytest.raises(ValueError):
        create_execution_plan(llm, business_request)


def test_self_dependency_is_rejected(business_request):
    tasks = [
        create_task(
            "task_1",
            "sales_performance_analysis",
            dependencies=["task_1"],
        ),
    ]

    llm = create_mock_llm(tasks)

    with pytest.raises(ValueError):
        create_execution_plan(llm, business_request)


def test_circular_dependencies_are_rejected(business_request):
    tasks = [
        create_task(
            "task_1",
            "sales_performance_analysis",
            dependencies=["task_2"],
        ),
        create_task(
            "task_2",
            "stock_level_monitoring",
            dependencies=["task_1"],
        ),
    ]

    llm = create_mock_llm(tasks)

    with pytest.raises(ValueError):
        create_execution_plan(llm, business_request)


# Task assignment and status validation tests


def test_assigned_agent_must_be_none(business_request):
    tasks = [
        create_task(
            "task_1",
            "sales_performance_analysis",
            assigned_agent="SalesAgent",
        ),
    ]

    llm = create_mock_llm(tasks)

    with pytest.raises(ValueError):
        create_execution_plan(llm, business_request)


def test_task_status_must_be_pending(business_request):
    tasks = [
        create_task(
            "task_1",
            "sales_performance_analysis",
            status="running",
        ),
    ]

    llm = create_mock_llm(tasks)

    with pytest.raises(ValueError):
        create_execution_plan(llm, business_request)


def test_available_agents_accepts_marketing_and_finance_capabilities(
    business_request,
):
    tasks = [
        create_task("task_1", "revenue_analysis"),
        create_task(
            "task_2",
            "marketing_budget_recommendations",
            dependencies=["task_1"],
        ),
    ]

    llm = create_mock_llm(tasks)

    result = create_execution_plan(
        llm,
        business_request,
        available_agents={"MarketingAgent", "FinanceAgent"},
    )

    assert len(result) == 2
    assert result[0].required_capability == "revenue_analysis"
    assert result[1].required_capability == "marketing_budget_recommendations"


def test_available_agents_rejects_unimplemented_agent_capability(
    business_request,
):
    tasks = [
        create_task("task_1", "sales_performance_analysis"),
    ]

    llm = create_mock_llm(tasks)

    with pytest.raises(ValueError, match="Unknown capability"):
        create_execution_plan(
            llm,
            business_request,
            available_agents={"MarketingAgent", "FinanceAgent"},
        )


def test_planner_prompt_includes_dag_safe_consolidation_rule(business_request):
    tasks = [create_task("task_1", "profit_margin_calculation")]
    llm = create_mock_llm(tasks)

    create_execution_plan(
        llm,
        business_request,
        available_agents={"MarketingAgent", "FinanceAgent"},
    )

    prompt = llm.with_structured_output.return_value.invoke.call_args.args[0]
    assert "SAME dependency level" in prompt
    assert "cross-department dependency" in prompt


def test_cross_department_chain_revisiting_same_agent_is_accepted(
    business_request,
):
    tasks = [
        create_task("T1", "revenue_analysis"),
        create_task(
            "T2",
            "marketing_budget_recommendations",
            dependencies=["T1"],
        ),
        create_task(
            "T3",
            "financial_feasibility_assessment",
            dependencies=["T2"],
        ),
    ]
    llm = create_mock_llm(tasks)

    result = create_execution_plan(
        llm,
        business_request,
        available_agents={"MarketingAgent", "FinanceAgent"},
    )

    assert [t.task_id for t in result] == ["T1", "T2", "T3"]
    assert result[1].dependencies == ["T1"]
    assert result[2].dependencies == ["T2"]


def test_planner_prompt_includes_adaptive_complexity_guidance(business_request):
    low_req = business_request.model_copy(
        update={"complexity_level": "low", "complexity_score": 1}
    )
    llm_low = create_mock_llm([create_task("T1", "revenue_analysis")])
    create_execution_plan(llm_low, low_req, available_agents={"FinanceAgent"})
    prompt_low = llm_low.with_structured_output.return_value.invoke.call_args.args[0]
    assert "Query Complexity: LOW (score=1/10)" in prompt_low
    assert "prefer 1 focused task" in prompt_low

    high_req = business_request.model_copy(
        update={"complexity_level": "high", "complexity_score": 8}
    )
    llm_high = create_mock_llm([create_task("T1", "revenue_analysis")])
    create_execution_plan(llm_high, high_req, available_agents={"FinanceAgent"})
    prompt_high = llm_high.with_structured_output.return_value.invoke.call_args.args[0]
    assert "Query Complexity: HIGH (score=8/10)" in prompt_high
    assert "cross-department DAG dependencies" in prompt_high
