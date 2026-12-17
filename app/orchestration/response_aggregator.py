
from typing import Any

from app.contracts.response_contracts import (
    DepartmentSummary,
    FinalResponse,
)
from app.contracts.prediction_contracts import PredictionOutput
from app.contracts.optimization_contracts import OptimizationOutput


def _to_dict(value: Any) -> dict:
    """Convert a Pydantic model or dictionary into a dictionary."""

    if isinstance(value, dict):
        return value

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="python")

    return {}


def _extract_component_errors(errors: list) -> list[str]:
    """Convert structured component errors into readable strings."""

    extracted = []

    for error in errors:
        if isinstance(error, dict):
            code = error.get("code", "unknown")
            message = error.get("message", str(error))
            extracted.append(f"{code}: {message}")

        elif hasattr(error, "model_dump"):
            error_data = error.model_dump()
            code = error_data.get("code", "unknown")
            message = error_data.get("message", str(error))
            extracted.append(f"{code}: {message}")

        else:
            extracted.append(str(error))

    return extracted


def _build_department_summaries(
    agent_results: dict[str, Any],
) -> list[DepartmentSummary]:

    summaries = []

    for result in agent_results.values():

        data = _to_dict(result)

        if not data:
            continue

        summary = DepartmentSummary(
            agent_name=data.get("agent_name", "UnknownAgent"),
            status=data.get("status", "failed"),
            summary=data.get("summary", ""),
            findings=[
                _to_dict(item) or item
                for item in data.get("findings", [])
            ],
            metrics=data.get("metrics", {}),
            recommendations=[
                _to_dict(item) or item
                for item in data.get("recommendations", [])
            ],
            assumptions=data.get("assumptions", []),
            risks=data.get("risks", []),
            errors=[
                str(error)
                for error in data.get("errors", [])
            ],
        )

        summaries.append(summary)

    return summaries


def _build_overview(
    department_summaries: list[DepartmentSummary],
    prediction: PredictionOutput | None,
    optimization: OptimizationOutput | None,
) -> str:

    completed_agents = sum(
        1
        for item in department_summaries
        if item.status == "completed"
    )

    partial_agents = sum(
        1
        for item in department_summaries
        if item.status == "partial"
    )

    failed_agents = sum(
        1
        for item in department_summaries
        if item.status == "failed"
    )

    parts = [
        f"Department results: {len(department_summaries)}",
        f"Completed: {completed_agents}",
        f"Partial: {partial_agents}",
        f"Failed: {failed_agents}",
    ]

    if prediction is not None:
        parts.append(
            f"Prediction status: {prediction.status}"
        )

    if optimization is not None:
        parts.append(
            f"Optimization status: {optimization.status}"
        )

    return " | ".join(parts)


def aggregate_final_response(
    state: dict[str, Any],
) -> FinalResponse:
    """
    Aggregate department, prediction, and optimization results
    into one validated FinalResponse.
    """

    department_summaries = _build_department_summaries(
        state.get("agent_results", {})
    )

    prediction_data = state.get("prediction_results")

    prediction = None

    if prediction_data:
        prediction = PredictionOutput.model_validate(
            prediction_data
        )

    optimization_data = state.get("optimization_results")

    optimization = None

    if optimization_data:
        optimization = OptimizationOutput.model_validate(
            optimization_data
        )

    pending_components = list(
        state.get("pending_components", [])
    )

    errors = [
        str(error)
        for error in state.get("errors", [])
    ]

    assumptions = []
    risks = []

    for department in department_summaries:
        assumptions.extend(department.assumptions)
        risks.extend(department.risks)

        errors.extend(department.errors)

    if prediction is not None:
        assumptions.extend(prediction.assumptions)
        risks.extend(prediction.risks)

        errors.extend(
            _extract_component_errors(prediction.errors)
        )

    if optimization is not None:
        assumptions.extend(optimization.assumptions)

        errors.extend(
            _extract_component_errors(optimization.errors)
        )

    component_statuses = [
        item.status
        for item in department_summaries
    ]

    if prediction is not None:
        component_statuses.append(prediction.status)

    if optimization is not None:
        component_statuses.append(optimization.status)

    has_successful_result = any(
        status in ("completed", "partial")
        for status in component_statuses
    )

    has_failure = any(
        status == "failed"
        for status in component_statuses
    )

    if (
        not has_successful_result
        and (has_failure or errors)
    ):
        workflow_status = "failed"

    elif (
        pending_components
        or errors
        or has_failure
        or "partial" in component_statuses
        or not component_statuses
    ):
        workflow_status = "partial"

    else:
        workflow_status = "completed"

    overview = _build_overview(
        department_summaries,
        prediction,
        optimization,
    )

    return FinalResponse(
        request_id=state.get("request_id", ""),
        workflow_status=workflow_status,
        overview=overview,
        department_summaries=department_summaries,
        prediction=prediction,
        optimization=optimization,
        pending_components=pending_components,
        assumptions=list(dict.fromkeys(assumptions)),
        risks=list(dict.fromkeys(risks)),
        errors=list(dict.fromkeys(errors)),
    )
