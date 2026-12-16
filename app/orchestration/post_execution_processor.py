
from typing import Callable

from app.contracts.workflow_state import BusinessState
from app.contracts.supervisor_schemas import BusinessRequest

from app.contracts.prediction_contracts import (
    PredictionInput,
    PredictionOutput,
)

from app.contracts.optimization_contracts import (
    OptimizationInput,
    OptimizationOutput,
)


def _validate_output(model, result):
    """
    Convert the component result into the expected Pydantic model.
    Supports dictionaries and Pydantic objects.
    """

    if isinstance(result, model):
        return result

    if hasattr(result, "model_dump"):
        result = result.model_dump()

    return model.model_validate(result)


def _add_pending_component(
    state: BusinessState,
    component_name: str
):
    pending = state.setdefault("pending_components", [])

    if component_name not in pending:
        pending.append(component_name)


def process_post_execution(
    state: BusinessState,
    request: BusinessRequest,
    prediction_component: Callable | None = None,
    optimization_engine: Callable | None = None,
) -> BusinessState:

    request_id = state["request_id"]

    # Convert department results into dictionaries
    agent_results = {
        task_id: (
            result.model_dump()
            if hasattr(result, "model_dump")
            else result
        )
        for task_id, result in state.get("agent_results", {}).items()
    }

    # ----------------------------------
    # 1. Prediction Component
    # ----------------------------------

    prediction_available = not request.requires_prediction

    if request.requires_prediction:

        if prediction_component is None:
            _add_pending_component(state, "Prediction")

        else:
            try:
                prediction_input = PredictionInput(
                    request_id=request_id,
                    user_query=request.user_query,
                    objective=request.objective,
                    time_period=request.time_period,
                    agent_results=agent_results,
                )

                raw_prediction = prediction_component(
                    prediction_input
                )

                prediction_output = _validate_output(
                    PredictionOutput,
                    raw_prediction
                )

                if prediction_output.request_id != request_id:
                    raise ValueError(
                        "Prediction request_id mismatch."
                    )

                state["prediction_results"] = (
                    prediction_output.model_dump()
                )

                prediction_status = prediction_output.status.lower()

                prediction_available = (
                    prediction_status == "completed"
                )

                if not prediction_available:
                    state["errors"].append(
                        "Prediction component did not complete successfully."
                    )

       
            except Exception as exc:
                prediction_available = False

                _add_pending_component(state, "Prediction")

                state["errors"].append(
                    f"Prediction component error: {str(exc)}"
                )

    # ----------------------------------
    # 2. Optimization Engine
    # ----------------------------------

    if request.requires_optimization:

        # Wait if required prediction is unavailable
        if (
            request.requires_prediction
            and not prediction_available
        ):
            _add_pending_component(state, "Optimization")

        elif optimization_engine is None:
            _add_pending_component(state, "Optimization")

        else:
            try:
                optimization_input = OptimizationInput(
                    request_id=request_id,
                    objective=request.objective,
                    constraints=request.constraints,
                    agent_results=agent_results,
                    prediction_results=state.get(
                        "prediction_results", {}
                    ),
                )

                raw_optimization = optimization_engine(
                    optimization_input
                )

                optimization_output = _validate_output(
                    OptimizationOutput,
                    raw_optimization
                )

                if optimization_output.request_id != request_id:
                    raise ValueError(
                        "Optimization request_id mismatch."
                    )

                state["optimization_results"] = (
                    optimization_output.model_dump()
                )

                state["scenarios"] = [
                    scenario.model_dump()
                    for scenario in optimization_output.scenarios
                ]

            except Exception as exc:
                state["errors"].append(
                    f"Optimization component error: {str(exc)}"
                )

    return state
