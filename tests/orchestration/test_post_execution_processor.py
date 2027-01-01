from app.contracts.supervisor_schemas import BusinessRequest
from app.contracts.optimization_contracts import OptimizationOutput

from app.orchestration.post_execution_processor import (
    process_post_execution,
)


def create_state():
    return {
        "request_id": "test-001",
        "agent_results": {},
    }


def test_optimization_engine_unavailable():

    request = BusinessRequest(
        user_query="Optimize inventory.",
        objective="Minimize inventory costs.",
        requires_optimization=True,
    )

    state = process_post_execution(
        state=create_state(),
        request=request,
    )

    assert "Optimization" in state["pending_components"]
    assert state.get("optimization_results") is None


def test_optimization_request_id_mismatch():

    request = BusinessRequest(
        user_query="Optimize inventory.",
        objective="Minimize inventory costs.",
        requires_optimization=True,
    )

    def wrong_request_id_optimization(optimization_input):
        return OptimizationOutput(
            request_id="wrong-request-id",
            status="completed",
        )

    state = process_post_execution(
        state=create_state(),
        request=request,
        optimization_engine=wrong_request_id_optimization,
    )

    assert state.get("optimization_results") is None
    assert "Optimization" in state["pending_components"]
    assert any(
        "request_id mismatch" in error
        for error in state["errors"]
    )


def test_optimization_runs_directly_from_agent_results():

    request = BusinessRequest(
        user_query="Optimize inventory.",
        objective="Minimize inventory costs.",
        constraints={"budget": 50000},
        decision_variables=["reorder_qty"],
        requires_optimization=True,
    )

    optimization_called = False

    def optimization_engine(optimization_input):
        nonlocal optimization_called
        optimization_called = True

        assert optimization_input.constraints == {"budget": 50000}
        assert optimization_input.decision_variables == ["reorder_qty"]
        assert "SalesAgent" in optimization_input.agent_results

        return OptimizationOutput(
            request_id=optimization_input.request_id,
            status="completed",
            scenarios=[
                {
                    "scenario_id": "SCN-BALANCED",
                    "name": "Balanced Scenario",
                    "description": "Optimized inventory allocation.",
                    "decisions": {"product_A": 100},
                    "feasible": True,
                    "solver_status": "optimal",
                }
            ],
        )

    state = create_state()
    state["agent_results"] = {
        "S1": {
            "request_id": "test-001",
            "task_id": "S1",
            "agent_name": "SalesAgent",
            "status": "completed",
            "summary": "Sales baseline ready.",
            "data": {"units": 200},
        }
    }

    state = process_post_execution(
        state=state,
        request=request,
        optimization_engine=optimization_engine,
    )

    assert optimization_called is True
    assert state["optimization_results"]["status"] == "completed"
    assert len(state["scenarios"]) == 1
    assert state["scenarios"][0]["scenario_id"] == "SCN-BALANCED"
    assert state["scenarios"][0]["solver_status"] == "optimal"
    assert state.get("pending_components", []) == []
    assert state.get("errors", []) == []


def test_optimization_exception_marks_pending_and_records_error():

    request = BusinessRequest(
        user_query="Optimize budget.",
        objective="Maximize profit.",
        requires_optimization=True,
    )

    def crashing_optimizer(optimization_input):
        raise RuntimeError("Solver crashed")

    state = process_post_execution(
        state=create_state(),
        request=request,
        optimization_engine=crashing_optimizer,
    )

    assert "Optimization" in state["pending_components"]
    assert any("Solver crashed" in error for error in state["errors"])
