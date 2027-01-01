from app.orchestration.run_supervisor import run_supervisor

from app.contracts.optimization_contracts import (
    OptimizationInput,
    OptimizationOutput,
    Scenario,
)
from tests.orchestration.conftest import offline_supervisor


def test_mock_integration(offline_supervisor):

    execution_log = []

    def mock_optimization(optimization_input: OptimizationInput):

        execution_log.append("Optimization")

        assert optimization_input.request_id
        assert optimization_input.constraints == {"budget": 50000}
        assert optimization_input.decision_variables == ["inventory_allocation"]
        assert not hasattr(optimization_input, "prediction_results")

        return OptimizationOutput(
            request_id=optimization_input.request_id,
            status="completed",
            scenarios=[
                Scenario(
                    scenario_id="SCN-BALANCED",
                    name="Balanced Scenario",
                    description="Test scenario with sample allocation",
                    decisions={
                        "product_A": 60,
                        "product_B": 40,
                    },
                    objective_value=1000.0,
                    metrics={
                        "test_metric": "mock_value"
                    },
                    feasible=True,
                    solver_status="optimal",
                )
            ],
            recommended_scenario_id="SCN-BALANCED",
            evaluation={
                "test": "Mock optimization completed"
            },
            assumptions=["Mock optimization data"],
            errors=[],
        )

    llm = offline_supervisor

    state = run_supervisor(
        llm=llm,
        user_query=(
            "Analyze the company's sales performance over "
            "the last six months and determine the optimal "
            "inventory allocation under a budget of $50,000."
        ),
        optimization_engine=mock_optimization,
    )

    assert execution_log == ["Optimization"], (
        "Optimization did not execute as expected!"
    )

    assert state["optimization_results"]["status"] == "completed"
    assert len(state["scenarios"]) == 1
    assert state["scenarios"][0]["scenario_id"] == "SCN-BALANCED"
    assert state["scenarios"][0]["solver_status"] == "optimal"
    assert "Optimization" not in state["pending_components"]
    assert not state["errors"], (
        f"Unexpected errors: {state['errors']}"
    )
