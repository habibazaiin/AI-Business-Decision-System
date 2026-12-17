
# from app.orchestration.llm_config import get_llm
from app.orchestration.run_supervisor import run_supervisor

from app.contracts.prediction_contracts import PredictionOutput
from app.contracts.optimization_contracts import OptimizationOutput
from tests.orchestration.conftest import offline_supervisor


USER_QUERY = (
    "Analyze the company's sales performance over "
    "the last six months, forecast demand for the "
    "next three months, and determine the optimal "
    "inventory allocation under a budget of $50,000 "
    "based on the forecast."
)
def test_prediction_failure_blocks_optimization(offline_supervisor):

    llm = offline_supervisor
    optimization_called = False

    def failed_prediction(prediction_input):
        return PredictionOutput(
            request_id=prediction_input.request_id,
            status="failed",
            errors=[
                {
                    "code": "MOCK_FAILURE",
                    "message": "Mock prediction failure"
                }
            ],
        )

    def should_not_run_optimization(optimization_input):
        nonlocal optimization_called
        optimization_called = True

        return OptimizationOutput(
            request_id=optimization_input.request_id,
            status="completed",
        )

    state = run_supervisor(
        llm=llm,
        user_query=USER_QUERY,
        prediction_component=failed_prediction,
        optimization_engine=should_not_run_optimization,
    )

    assert state["prediction_results"]["status"] == "failed"
    assert optimization_called is False
    assert "Optimization" in state["pending_components"]
    assert len(state["errors"]) > 0


def test_prediction_request_id_mismatch(offline_supervisor):

    llm = offline_supervisor

    def wrong_request_id_prediction(prediction_input):
        return PredictionOutput(
            request_id="wrong-request-id",
            status="completed",
            forecasts={
                "test": {
                    "target": "test",
                    "periods": ["2027-01", "2027-02", "2027-03"],
                    "predicted_values": [1, 2, 3]
                }
            },
        )

    state = run_supervisor(
        llm=llm,
        user_query=USER_QUERY,
        prediction_component=wrong_request_id_prediction,
        optimization_engine=None,
    )

    assert state["prediction_results"] == {}
    assert "Prediction" in state["pending_components"]
    assert "Optimization" in state["pending_components"]

    assert any(
        "request_id mismatch" in error
        for error in state["errors"]
    )


def test_invalid_optimization_output(offline_supervisor):

    llm = offline_supervisor

    def successful_prediction(prediction_input):
        return PredictionOutput(
            request_id=prediction_input.request_id,
            status="completed",
            forecasts={
                "test": {
                    "target": "test",
                    "periods": ["2027-01", "2027-02", "2027-03"],
                    "predicted_values": [100, 110, 120]
                }
            },
        )

    def invalid_optimization(optimization_input):
        return {
            "request_id": optimization_input.request_id,
            "status": "completed",
            "scenarios": "this should be a list",
        }

    state = run_supervisor(
        llm=llm,
        user_query=USER_QUERY,
        prediction_component=successful_prediction,
        optimization_engine=invalid_optimization,
    )

    assert state["prediction_results"]["status"] == "completed"
    assert state["optimization_results"] == {}
    assert "Optimization" in state["pending_components"]

    assert any(
        "Optimization component error" in error
        for error in state["errors"]
    )


def test_partial_prediction_blocks_optimization(offline_supervisor):

    llm = offline_supervisor
    optimization_called = False

    def partial_prediction(prediction_input):
        return PredictionOutput(
            request_id=prediction_input.request_id,
            status="partial",
            forecasts={}
        )

    def should_not_run_optimization(optimization_input):
        nonlocal optimization_called
        optimization_called = True

        return OptimizationOutput(
            request_id=optimization_input.request_id,
            status="completed",
        )

    state = run_supervisor(
        llm=llm,
        user_query=USER_QUERY,
        prediction_component=partial_prediction,
        optimization_engine=should_not_run_optimization,
    )

    assert state["prediction_results"]["status"] == "partial"
    assert optimization_called is False
    assert "Prediction" in state["pending_components"]
    assert "Optimization" in state["pending_components"]


def test_partial_optimization_preserves_results(offline_supervisor):

    llm = offline_supervisor

    def successful_prediction(prediction_input):
        return PredictionOutput(
            request_id=prediction_input.request_id,
            status="completed",
        )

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
                }
            ],
        )

    state = run_supervisor(
        llm=llm,
        user_query=USER_QUERY,
        prediction_component=successful_prediction,
        optimization_engine=partial_optimization,
    )

    assert state["optimization_results"]["status"] == "partial"
    assert len(state["optimization_results"]["scenarios"]) == 1
    assert len(state["scenarios"]) == 1
    assert "Optimization" in state["pending_components"]

    assert any(
        "status: partial" in error
        for error in state["errors"]
    )


def test_failed_optimization_preserves_output(offline_supervisor):

    llm = offline_supervisor

    def successful_prediction(prediction_input):
        return PredictionOutput(
            request_id=prediction_input.request_id,
            status="completed",
        )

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
        prediction_component=successful_prediction,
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

    def successful_prediction(prediction_input):
        return PredictionOutput(
            request_id=prediction_input.request_id,
            status="completed",
        )

    def crashing_optimization(optimization_input):
        raise RuntimeError("Mock optimization crash")

    state = run_supervisor(
        llm=llm,
        user_query=USER_QUERY,
        prediction_component=successful_prediction,
        optimization_engine=crashing_optimization,
    )

    assert state["optimization_results"] == {}
    assert "Optimization" in state["pending_components"]

    assert any(
        "Mock optimization crash" in error
        for error in state["errors"]
    )
