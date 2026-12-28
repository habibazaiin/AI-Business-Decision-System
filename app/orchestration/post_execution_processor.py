
from typing import Callable

from app.contracts.workflow_state import BusinessState
from app.contracts.supervisor_schemas import BusinessRequest

from app.contracts.prediction_contracts import PredictionOutput
from app.contracts.optimization_contracts import OptimizationOutput

from app.orchestration.input_builder import (
    build_prediction_input,
    build_optimization_input,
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


def _add_error(
    state: BusinessState,
    message: str
):
    errors = state.setdefault("errors", [])
    errors.append(message)


def _store_optimization_results(
    state: BusinessState,
    optimization_output: OptimizationOutput
):
    """
    Preserve optimization output and any generated scenarios,
    including partial or failed outputs.
    """

    state["optimization_results"] = (
        optimization_output.model_dump()
    )

    state["scenarios"] = [
        scenario.model_dump()
        for scenario in optimization_output.scenarios
    ]


def process_post_execution(
    state: BusinessState,
    request: BusinessRequest,
    prediction_component: Callable | None = None,
    optimization_engine: Callable | None = None,
) -> BusinessState:

    request_id = state["request_id"]

    prediction_available = not request.requires_prediction

    # ----------------------------------
    # 1. Prediction Component
    # ----------------------------------

    if request.requires_prediction:

        if prediction_component is None:

            _add_pending_component(
                state,
                "Prediction"
            )

        else:
            try:
                prediction_input = build_prediction_input(
                    request=request,
                    request_id=request_id,
                    agent_results=state.get("agent_results", {})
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

                # Preserve valid output regardless of status.
                state["prediction_results"] = (
                    prediction_output.model_dump()
                )

                prediction_available = (
                    prediction_output.status == "completed"
                )

                if not prediction_available:

                    _add_pending_component(
                        state,
                        "Prediction"
                    )

                    _add_error(
                        state,
                        (
                            "Prediction component returned "
                            f"status: {prediction_output.status}."
                        )
                    )

            except Exception as exc:

                prediction_available = False

                _add_pending_component(
                    state,
                    "Prediction"
                )

                _add_error(
                    state,
                    f"Prediction component error: {str(exc)}"
                )

    # ----------------------------------
    # 2. Optimization Engine
    # ----------------------------------

    if request.requires_optimization:

        # Optimization must wait until required prediction
        # has completed successfully.
        if (
            request.requires_prediction
            and not prediction_available
        ):

            _add_pending_component(
                state,
                "Optimization"
            )

        elif optimization_engine is None:

            _add_pending_component(
                state,
                "Optimization"
            )

        else:
            try:
                optimization_input = build_optimization_input(
                    request=request,
                    request_id=request_id,
                    agent_results=state.get("agent_results", {}),
                    prediction_results=state.get(
                        "prediction_results", {}
                    )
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

                # Preserve output and generated scenarios.
                _store_optimization_results(
                    state,
                    optimization_output
                )

                if optimization_output.status != "completed":

                    _add_pending_component(
                        state,
                        "Optimization"
                    )

                    _add_error(
                        state,
                        (
                            "Optimization component returned "
                            f"status: {optimization_output.status}."
                        )
                    )

            except Exception as exc:

                _add_pending_component(
                    state,
                    "Optimization"
                )

                _add_error(
                    state,
                    f"Optimization component error: {str(exc)}"
                )

    return state
