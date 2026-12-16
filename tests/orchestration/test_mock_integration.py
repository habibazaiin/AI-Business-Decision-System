
from app.orchestration.llm_config import get_llm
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


# Track execution order
execution_log = []


# ==========================================
# 1. Mock Prediction Component
# ==========================================

def mock_prediction(prediction_input: PredictionInput):

    print("\n[MOCK PREDICTION] Executing...")

    execution_log.append("Prediction")

    print("Request ID:", prediction_input.request_id)
    print("Objective:", prediction_input.objective)

    # Sample data ONLY for integration testing
    return PredictionOutput(
        request_id=prediction_input.request_id,
        status="completed",
        forecasts={
            "next_3_months": {
                "product_A": [100, 110, 120],
                "product_B": [80, 85, 90],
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

    print("\n[MOCK OPTIMIZATION] Executing...")

    execution_log.append("Optimization")

    print("Request ID:", optimization_input.request_id)

    # Verify Prediction results reached Optimization
    assert optimization_input.prediction_results, (
        "Prediction results were not passed to Optimization!"
    )

    print("Received Prediction Results:")
    print(optimization_input.prediction_results)

    # Sample scenario ONLY for integration testing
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

llm = get_llm()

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

print("\n========== EXECUTION ORDER ==========")
print(execution_log)

print("\n========== PREDICTION RESULTS ==========")
print(state["prediction_results"])

print("\n========== OPTIMIZATION RESULTS ==========")
print(state["optimization_results"])

print("\n========== SCENARIOS ==========")
print(state["scenarios"])

print("\n========== PENDING COMPONENTS ==========")
print(state["pending_components"])

print("\n========== ERRORS ==========")
print(state["errors"])


# ==========================================
# 5. Assertions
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

print("\nSUCCESS: MOCK INTEGRATION TEST PASSED!")
