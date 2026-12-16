
from app.orchestration.llm_config import get_llm
from app.orchestration.run_supervisor import run_supervisor

from app.contracts.prediction_contracts import PredictionOutput
from app.contracts.optimization_contracts import OptimizationOutput


llm = get_llm()

USER_QUERY = (
    "Analyze the company's sales performance over "
    "the last six months, forecast demand for the "
    "next three months, and determine the optimal "
    "inventory allocation under a budget of $50,000 "
    "based on the forecast."
)


# ==========================================
# TEST 1: Prediction returns failed status
# ==========================================

print("\n========== TEST 1: PREDICTION FAILURE ==========")

optimization_called = False


def failed_prediction(prediction_input):

    return PredictionOutput(
        request_id=prediction_input.request_id,
        status="failed",
        errors=["Mock prediction failure"],
    )


def should_not_run_optimization(optimization_input):

    global optimization_called
    optimization_called = True

    return OptimizationOutput(
        request_id=optimization_input.request_id,
        status="completed",
    )


state1 = run_supervisor(
    llm=llm,
    user_query=USER_QUERY,
    prediction_component=failed_prediction,
    optimization_engine=should_not_run_optimization,
)

print("Prediction status:", state1["prediction_results"]["status"])
print("Optimization called:", optimization_called)
print("Pending:", state1["pending_components"])
print("Errors:", state1["errors"])

assert state1["prediction_results"]["status"] == "failed"
assert optimization_called is False
assert "Optimization" in state1["pending_components"]
assert len(state1["errors"]) > 0

print("TEST 1 PASSED!")


# ==========================================
# TEST 2: Prediction returns wrong request_id
# ==========================================

print("\n========== TEST 2: REQUEST ID MISMATCH ==========")

def wrong_request_id_prediction(prediction_input):

    return PredictionOutput(
        request_id="wrong-request-id",
        status="completed",
        forecasts={"test": [1, 2, 3]},
    )


state2 = run_supervisor(
    llm=llm,
    user_query=USER_QUERY,
    prediction_component=wrong_request_id_prediction,
    optimization_engine=None,
)

print("Prediction results:", state2["prediction_results"])
print("Pending:", state2["pending_components"])
print("Errors:", state2["errors"])

assert state2["prediction_results"] == {}
assert "Prediction" in state2["pending_components"]
assert "Optimization" in state2["pending_components"]
assert any("request_id mismatch" in error for error in state2["errors"])

print("TEST 2 PASSED!")


# ==========================================
# TEST 3: Optimization returns invalid output
# ==========================================

print("\n========== TEST 3: INVALID OPTIMIZATION OUTPUT ==========")


def successful_prediction(prediction_input):

    return PredictionOutput(
        request_id=prediction_input.request_id,
        status="completed",
        forecasts={"test": [100, 110, 120]},
    )


def invalid_optimization(optimization_input):

    return {
        "request_id": optimization_input.request_id,
        "status": "completed",
        "scenarios": "this should be a list",
    }


state3 = run_supervisor(
    llm=llm,
    user_query=USER_QUERY,
    prediction_component=successful_prediction,
    optimization_engine=invalid_optimization,
)

print("Prediction status:", state3["prediction_results"]["status"])
print("Optimization results:", state3["optimization_results"])
print("Pending:", state3["pending_components"])
print("Errors:", state3["errors"])

assert state3["prediction_results"]["status"] == "completed"
assert state3["optimization_results"] == {}
assert any("Optimization component error" in error for error in state3["errors"])

print("TEST 3 PASSED!")


# ==========================================
# FINAL RESULT
# ==========================================

print("\n======================================")
print("ALL FAILURE HANDLING TESTS PASSED!")
print("======================================")
