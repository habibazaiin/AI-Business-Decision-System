
# from app.orchestration.llm_config import get_llm
from app.orchestration.run_supervisor import run_supervisor

from app.contracts.prediction_contracts import (
    PredictionInput,
    PredictionOutput,
)

from app.contracts.optimization_contracts import (
    OptimizationInput,
    OptimizationOutput,
    Scenario,
)
from tests.orchestration.conftest import offline_supervisor


def test_mock_integration( offline_supervisor):

    execution_log = []

    # ==========================================
    # 1. Mock Prediction Component
    # ==========================================

    def mock_prediction(prediction_input: PredictionInput):

        execution_log.append("Prediction")

        assert prediction_input.request_id
        assert prediction_input.objective

        return PredictionOutput(
            request_id=prediction_input.request_id,
            status="completed",
            forecasts={
                "product_A": {
                    "target": "product_A",
                    "periods": ["2027-01", "2027-02", "2027-03"],
                    "predicted_values": [100, 110, 120],
                    "unit": "units"
                },
                "product_B": {
                    "target": "product_B",
                    "periods": ["2027-01", "2027-02", "2027-03"],
                    "predicted_values": [80, 85, 90],
                    "unit": "units"
                }
            },
            metrics={
                "test_metric": "mock_value"
            },
            assumptions=["Mock prediction data"],
            risks=[],
            errors=[],
        )

    # ==========================================
    # 2. Mock Optimization Engine
    # ==========================================

    def mock_optimization(optimization_input: OptimizationInput):

        execution_log.append("Optimization")

        assert optimization_input.request_id

        # Verify Prediction results reached Optimization
        assert optimization_input.prediction_results, (
            "Prediction results were not passed to Optimization!"
        )

        assert "forecasts" in optimization_input.prediction_results

        return OptimizationOutput(
            request_id=optimization_input.request_id,
            status="completed",
            scenarios=[
                Scenario(
                    scenario_id="A",
                    name="Mock Scenario A",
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
                )
            ],
            recommended_scenario_id="A",
            evaluation={
                "test": "Mock optimization completed"
            },
            assumptions=["Mock optimization data"],
            errors=[],
        )

    # ==========================================
    # 3. Run Supervisor
    # ==========================================

    llm = offline_supervisor

    state = run_supervisor(
        llm=llm,
        user_query=(
            "Analyze the company's sales performance over "
            "the last six months, forecast demand for the "
            "next three months, and determine the optimal "
            "inventory allocation under a budget of $50,000 "
            "based on the forecast."
        ),
        prediction_component=mock_prediction,
        optimization_engine=mock_optimization,
    )

    # ==========================================
    # 4. Verify Integration
    # ==========================================

    assert execution_log == ["Prediction", "Optimization"], (
        "Components did not execute in the expected order!"
    )

    assert state["prediction_results"]["status"] == "completed"

    assert state["optimization_results"]["status"] == "completed"

    assert len(state["scenarios"]) == 1

    assert state["scenarios"][0]["scenario_id"] == "A"

    assert "Prediction" not in state["pending_components"]
    assert "Optimization" not in state["pending_components"]

    assert not state["errors"], (
        f"Unexpected errors: {state['errors']}"
    )
