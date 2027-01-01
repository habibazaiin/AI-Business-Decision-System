from app.orchestration.run_supervisor import run_supervisor
from app.contracts.optimization_contracts import OptimizationOutput
from tests.orchestration.conftest import offline_supervisor


USER_QUERY = (
    "Analyze the company's sales performance over "
    "the last six months and determine the optimal "
    "inventory allocation under a budget of $50,000."
)


def test_invalid_optimization_output(offline_supervisor):

    llm = offline_supervisor

    def invalid_optimization(optimization_input):
        return {
            "request_id": optimization_input.request_id,
            "status": "completed",
            "scenarios": "this should be a list",
        }

    state = run_supervisor(
        llm=llm,
        user_query=USER_QUERY,
        optimization_engine=invalid_optimization,
    )

    assert state["optimization_results"] == {}
    assert "Optimization" in state["pending_components"]

    assert any(
        "Optimization component error" in error
        for error in state["errors"]
    )


def test_partial_optimization_preserves_results(offline_supervisor):

    llm = offline_supervisor

    def partial_optimization(optimization_input):
        return OptimizationOutput(
            request_id=optimization_input.request_id,
            status="partial",
            scenarios=[
                {
                    "scenario_id": "scenario_1",
                    "name": "Partial Scenario",
                    "description": "A partially generated scenario",
                    "decisions": {
                        "product_A": 100
                    },
                    "objective_value": 5000,
                    "feasible": True,
                    "solver_status": "feasible",
                }
            ],
        )

    state = run_supervisor(
        llm=llm,
        user_query=USER_QUERY,
        optimization_engine=partial_optimization,
    )

    assert state["optimization_results"]["status"] == "partial"
    assert len(state["optimization_results"]["scenarios"]) == 1
    assert len(state["scenarios"]) == 1
    assert state["scenarios"][0]["solver_status"] == "feasible"
    assert "Optimization" in state["pending_components"]

    assert any(
        "status: partial" in error
        for error in state["errors"]
    )


def test_failed_optimization_preserves_output(offline_supervisor):

    llm = offline_supervisor

    def failed_optimization(optimization_input):
        return OptimizationOutput(
            request_id=optimization_input.request_id,
            status="failed",
            errors=[
                {
                    "code": "OPTIMIZATION_FAILURE",
                    "message": "Mock optimization failure"
                }
            ],
        )

    state = run_supervisor(
        llm=llm,
        user_query=USER_QUERY,
        optimization_engine=failed_optimization,
    )

    assert state["optimization_results"]["status"] == "failed"
    assert "Optimization" in state["pending_components"]

    assert any(
        "status: failed" in error
        for error in state["errors"]
    )


def test_optimization_exception_adds_pending(offline_supervisor):

    llm = offline_supervisor

    def crashing_optimization(optimization_input):
        raise RuntimeError("Mock optimization crash")

    state = run_supervisor(
        llm=llm,
        user_query=USER_QUERY,
        optimization_engine=crashing_optimization,
    )

    assert state["optimization_results"] == {}
    assert "Optimization" in state["pending_components"]

    assert any(
        "Mock optimization crash" in error
        for error in state["errors"]
    )
