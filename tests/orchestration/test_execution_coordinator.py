from app.contracts.agent_output import AgentOutput
from app.contracts.supervisor_schemas import BusinessRequest, Task
from app.orchestration import execution_coordinator as coordinator

#Agent Failure
def test_independent_agents_continue_after_failure(monkeypatch):

    called_agents = []

    def fake_get_agent_executor(agent_name):

        def executor(agent_input):

            called_agents.append(agent_name)

            if agent_name == "SalesAgent":
                raise RuntimeError("Sales mock failure")

            if agent_name == "FinanceAgent":
                return AgentOutput(
                    request_id="test-request-id",
                    task_id=agent_input.task_id,
                    agent_name=agent_name,
                    status="completed",
                    summary="Finance analysis completed",
                    data={"revenue": 100000},
                    findings=[],
                    metrics={},
                    assumptions=[],
                    risks=[],
                    recommendations=[],
                    errors=[],
                )

            raise AssertionError(
                f"{agent_name} should not have been executed"
            )

        return executor

    monkeypatch.setattr(
        coordinator,
        "get_agent_executor",
        fake_get_agent_executor
    )

    tasks = [
        Task(
            task_id="T1",
            description="Analyze sales performance",
            required_capability="sales_performance_analysis",
            assigned_agent="SalesAgent",
            dependencies=[],
        ),
        Task(
            task_id="T2",
            description="Analyze financial performance",
            required_capability="financial_analysis",
            assigned_agent="FinanceAgent",
            dependencies=[],
        ),
        Task(
            task_id="T3",
            description="Analyze marketing campaigns",
            required_capability="campaign_performance_analysis",
            assigned_agent="MarketingAgent",
            dependencies=["T1"],
        ),
    ]

    request = BusinessRequest(
        user_query="Analyze business performance",
        objective="Improve business performance",
        constraints={},
        time_period="last quarter",
        departments=["Sales", "Finance", "Marketing"],
        requires_prediction=False,
        requires_optimization=False,
    )

    state = {
        "request_id": "test-request-id",
        "execution_plan": [
            task.model_dump() for task in tasks
        ],
        "agent_results": {},
        "errors": [],
    }

    results = coordinator.execute_tasks(
        tasks=tasks,
        request=request,
        request_id="test-request-id",
        max_workers=3,
        state=state,
    )

    # Finance should succeed despite Sales failure
    assert "T2" in results
    assert results["T2"].status == "completed"

    # Finance result must be preserved
    assert "T2" in state["agent_results"]

    # Failed Sales result should not be preserved
    assert "T1" not in state["agent_results"]

    # Marketing should not execute
    assert "MarketingAgent" not in called_agents

    task_statuses = {
        task["task_id"]: task["status"]
        for task in state["execution_plan"]
    }

    assert task_statuses["T1"] == "failed"
    assert task_statuses["T2"] == "completed"
    assert task_statuses["T3"] == "blocked"

    # Errors should be recorded
    assert any(
        "Sales mock failure" in error
        for error in state["errors"]
    )

    assert any(
        "T3" in error
        for error in state["errors"]
    )

#Partial Output
def test_partial_agent_result_is_preserved_and_used(monkeypatch):

    called_agents = []

    def fake_get_agent_executor(agent_name):

        def executor(agent_input):

            called_agents.append(agent_name)

            # Sales returns partial results
            if agent_name == "SalesAgent":

                return AgentOutput(
                    request_id="test-request-id",
                    task_id=agent_input.task_id,
                    agent_name=agent_name,
                    status="partial",
                    summary="Partial sales analysis",

                    data={"revenue": 50000},

                    findings=[
                        {
                            "title": "Incomplete sales data",
                            "description": (
                                "Some monthly sales data is missing."
                            ),
                            "evidence": [
                                "Only six months of data are available."
                            ],
                        }
                    ],

                    metrics={},

                    assumptions=[],

                    risks=["Incomplete historical data"],

                    recommendations=[],

                    errors=[
                        {
                            "code": "MISSING_DATA",
                            "message": "Missing data for some months.",
                        }
                    ],
                )

            # Marketing depends on Sales
            if agent_name == "MarketingAgent":

                assert "T1" in agent_input.context

                return AgentOutput(
                    request_id="test-request-id",
                    task_id=agent_input.task_id,
                    agent_name=agent_name,
                    status="completed",
                    summary=(
                        "Marketing analysis completed "
                        "using partial sales data"
                    ),

                    data={
                        "campaign_recommendation":
                            "Review campaign performance"
                    },

                    findings=[],
                    metrics={},
                    assumptions=["Sales data is incomplete"],
                    risks=[],
                    recommendations=[],
                    errors=[],
                )

            raise AssertionError(
                f"Unexpected agent: {agent_name}"
            )

        return executor

    monkeypatch.setattr(
        coordinator,
        "get_agent_executor",
        fake_get_agent_executor
    )

    tasks = [
        Task(
            task_id="T1",
            description="Analyze sales performance",
            required_capability="sales_performance_analysis",
            assigned_agent="SalesAgent",
            dependencies=[],
        ),
        Task(
            task_id="T2",
            description="Analyze marketing performance",
            required_capability="campaign_performance_analysis",
            assigned_agent="MarketingAgent",
            dependencies=["T1"],
        ),
    ]

    request = BusinessRequest(
        user_query="Analyze sales and marketing",
        objective="Improve business performance",
        constraints={},
        time_period="last quarter",
        departments=["Sales", "Marketing"],
        requires_prediction=False,
        requires_optimization=False,
    )

    state = {
        "request_id": "test-request-id",
        "execution_plan": [
            task.model_dump() for task in tasks
        ],
        "agent_results": {},
        "errors": [],
    }

    results = coordinator.execute_tasks(
        tasks=tasks,
        request=request,
        request_id="test-request-id",
        max_workers=2,
        state=state,
    )

    # Sales partial result must be preserved
    assert results["T1"].status == "partial"
    assert state["agent_results"]["T1"].status == "partial"

    # Marketing must execute using Sales partial result
    assert "MarketingAgent" in called_agents
    assert results["T2"].status == "completed"

    # Both results must be preserved
    assert set(state["agent_results"].keys()) == {"T1", "T2"}

    # Both tasks should be completed or partially completed
    task_statuses = {
        task["task_id"]: task["status"]
        for task in state["execution_plan"]
    }

    assert task_statuses["T1"] == "partial"
    assert task_statuses["T2"] == "completed"


import pytest

#Circular Dependency
def test_circular_dependency_raises_error():

    tasks = [
        Task(
            task_id="T1",
            description="Sales analysis",
            required_capability="sales_performance_analysis",
            assigned_agent="SalesAgent",
            dependencies=["T2"],
        ),
        Task(
            task_id="T2",
            description="Finance analysis",
            required_capability="financial_analysis",
            assigned_agent="FinanceAgent",
            dependencies=["T1"],
        ),
    ]

    request = BusinessRequest(
        user_query="Analyze business performance",
        objective="Improve business performance",
        constraints={},
        time_period="last quarter",
        departments=["Sales", "Finance"],
        requires_prediction=False,
        requires_optimization=False,
    )

    state = {
        "request_id": "test-request-id",
        "execution_plan": [
            task.model_dump() for task in tasks
        ],
        "agent_results": {},
        "errors": [],
    }

    with pytest.raises(
        ValueError,
        match="No tasks are ready"
    ):
        coordinator.execute_tasks(
            tasks=tasks,
            request=request,
            request_id="test-request-id",
            max_workers=2,
            state=state,
        )

    # No agent should execute
    assert state["agent_results"] == {}

    # The cycle error should be recorded
    assert any(
        "cycles" in error
        for error in state["errors"]
    )


#Unknown Dependency

def test_unknown_dependency_raises_error():

    tasks = [
        Task(
            task_id="T1",
            description="Sales analysis",
            required_capability="sales_performance_analysis",
            assigned_agent="SalesAgent",
            dependencies=["T99"],
        ),
    ]

    request = BusinessRequest(
        user_query="Analyze sales",
        objective="Improve sales",
        constraints={},
        time_period="last quarter",
        departments=["Sales"],
        requires_prediction=False,
        requires_optimization=False,
    )

    state = {
        "request_id": "test-request-id",
        "execution_plan": [
            task.model_dump() for task in tasks
        ],
        "agent_results": {},
        "errors": [],
    }

    with pytest.raises(
        ValueError,
        match="unknown task T99"
    ):
        coordinator.execute_tasks(
            tasks=tasks,
            request=request,
            request_id="test-request-id",
            max_workers=2,
            state=state,
        )

    # No agent should execute
    assert state["agent_results"] == {}


#Duplicate Task IDs
def test_duplicate_task_ids_raise_error():

    tasks = [
        Task(
            task_id="T1",
            description="Sales analysis",
            required_capability="sales_performance_analysis",
            assigned_agent="SalesAgent",
            dependencies=[],
        ),
        Task(
            task_id="T1",
            description="Finance analysis",
            required_capability="financial_analysis",
            assigned_agent="FinanceAgent",
            dependencies=[],
        ),
    ]

    request = BusinessRequest(
        user_query="Analyze business performance",
        objective="Improve business performance",
        constraints={},
        time_period="last quarter",
        departments=["Sales", "Finance"],
        requires_prediction=False,
        requires_optimization=False,
    )

    state = {
        "request_id": "test-request-id",
        "execution_plan": [],
        "agent_results": {},
        "errors": [],
    }

    with pytest.raises(
        ValueError,
        match="Duplicate task IDs"
    ):
        coordinator.execute_tasks(
            tasks=tasks,
            request=request,
            request_id="test-request-id",
            max_workers=2,
            state=state,
        )

    assert state["agent_results"] == {}



def test_self_dependency_raises_error():

    task = Task(
        task_id="T1",
        description="Sales analysis",
        required_capability="sales_performance_analysis",
        assigned_agent="SalesAgent",
        dependencies=["T1"],
    )

    request = BusinessRequest(
        user_query="Analyze sales",
        objective="Improve sales",
    )

    with pytest.raises(
        ValueError,
        match="cannot depend on itself",
    ):
        coordinator.execute_tasks(
            tasks=[task],
            request=request,
            request_id="test-request-id",
            max_workers=2,
        )


def test_blocked_dependency_propagates_through_multiple_tasks(
    monkeypatch,
):

    called_agents = []

    def fake_get_agent_executor(agent_name):

        def executor(agent_input):

            called_agents.append(agent_name)

            if agent_name == "SalesAgent":
                raise RuntimeError("Sales failure")

            raise AssertionError(
                f"{agent_name} should not execute"
            )

        return executor

    monkeypatch.setattr(
        coordinator,
        "get_agent_executor",
        fake_get_agent_executor,
    )

    tasks = [
        Task(
            task_id="T1",
            description="Sales analysis",
            required_capability="sales_performance_analysis",
            assigned_agent="SalesAgent",
            dependencies=[],
        ),
        Task(
            task_id="T2",
            description="Marketing analysis",
            required_capability="campaign_performance_analysis",
            assigned_agent="MarketingAgent",
            dependencies=["T1"],
        ),
        Task(
            task_id="T3",
            description="Finance analysis",
            required_capability="cost_analysis",
            assigned_agent="FinanceAgent",
            dependencies=["T2"],
        ),
    ]

    request = BusinessRequest(
        user_query="Analyze business performance",
        objective="Improve business performance",
    )

    state = {
        "execution_plan": [
            task.model_dump() for task in tasks
        ],
        "agent_results": {},
        "errors": [],
    }

    results = coordinator.execute_tasks(
        tasks=tasks,
        request=request,
        request_id="test-request-id",
        max_workers=3,
        state=state,
    )

    statuses = {
        task["task_id"]: task["status"]
        for task in state["execution_plan"]
    }

    assert called_agents == ["SalesAgent"]

    assert results == {}
    assert state["agent_results"] == {}

    assert statuses == {
        "T1": "failed",
        "T2": "blocked",
        "T3": "blocked",
    }

    assert any("T2" in error for error in state["errors"])
    assert any("T3" in error for error in state["errors"])
