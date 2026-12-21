
from app.contracts.supervisor_schemas import BusinessRequest
from app.contracts.prediction_contracts import PredictionOutput
from app.contracts.optimization_contracts import OptimizationOutput

from app.orchestration.post_execution_processor import (
    process_post_execution,
)


def create_state():
    return {
        "request_id": "test-001",
        "agent_results": {},
    }


def test_prediction_exception_blocks_optimization():

    request = BusinessRequest(
        user_query="Forecast demand and optimize inventory.",
        objective="Optimize inventory allocation.",
        requires_prediction=True,
        requires_optimization=True,
    )

    optimization_called = False

    def crashing_prediction(prediction_input):
        raise RuntimeError("Prediction crashed")

    def optimization_engine(optimization_input):
        nonlocal optimization_called
        optimization_called = True

        return OptimizationOutput(
            request_id=optimization_input.request_id,
            status="completed",
        )

    state = process_post_execution(
        state=create_state(),
        request=request,
        prediction_component=crashing_prediction,
        optimization_engine=optimization_engine,
    )

    assert optimization_called is False
    assert "Prediction" in state["pending_components"]
    assert "Optimization" in state["pending_components"]
    assert any(
        "Prediction crashed" in error
        for error in state["errors"]
    )


def test_prediction_component_unavailable():

    request = BusinessRequest(
        user_query="Forecast demand.",
        objective="Forecast product demand.",
        requires_prediction=True,
        requires_optimization=False,
    )

    state = process_post_execution(
        state=create_state(),
        request=request,
    )

    assert "Prediction" in state["pending_components"]
    assert state.get("prediction_results") is None


def test_optimization_engine_unavailable():

    request = BusinessRequest(
        user_query="Optimize inventory.",
        objective="Minimize inventory costs.",
        requires_prediction=False,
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
        requires_prediction=False,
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


def test_optimization_runs_without_prediction_when_not_required():

    request = BusinessRequest(
        user_query="Optimize inventory.",
        objective="Minimize inventory costs.",
        requires_prediction=False,
        requires_optimization=True,
    )

    optimization_called = False

    def optimization_engine(optimization_input):
        nonlocal optimization_called
        optimization_called = True

        assert optimization_input.prediction_results == {}

        return OptimizationOutput(
            request_id=optimization_input.request_id,
            status="completed",
        )

    state = process_post_execution(
        state=create_state(),
        request=request,
        optimization_engine=optimization_engine,
    )

    assert optimization_called is True
    assert state["optimization_results"]["status"] == "completed"
    assert "Optimization" not in state.get("pending_components", [])


def test_successful_prediction_and_optimization():

    request = BusinessRequest(
        user_query="Forecast demand and optimize inventory.",
        objective="Optimize inventory allocation.",
        requires_prediction=True,
        requires_optimization=True,
    )

    def prediction_component(prediction_input):
        return PredictionOutput(
            request_id=prediction_input.request_id,
            status="completed",
        )

    def optimization_engine(optimization_input):
        assert optimization_input.prediction_results["status"] == "completed"

        return OptimizationOutput(
            request_id=optimization_input.request_id,
            status="completed",
            scenarios=[
                {
                    "scenario_id": "scenario_1",
                    "name": "Recommended Scenario",
                    "description": "Optimized inventory allocation.",
                    "decisions": {"product_A": 100},
                    "feasible": True,
                }
            ],
        )

    state = process_post_execution(
        state=create_state(),
        request=request,
        prediction_component=prediction_component,
        optimization_engine=optimization_engine,
    )

    assert state["prediction_results"]["status"] == "completed"
    assert state["optimization_results"]["status"] == "completed"
    assert len(state["scenarios"]) == 1
    assert state["scenarios"][0]["scenario_id"] == "scenario_1"
    assert state.get("pending_components", []) == []
    assert state.get("errors", []) == []
