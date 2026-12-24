from typing import Optional, Any

from app.contracts.agent_input import AgentInput
from app.contracts.supervisor_schemas import BusinessRequest, Task
from app.contracts.prediction_contracts import PredictionInput
from app.contracts.optimization_contracts import OptimizationInput


def _dump_items(items: Any) -> list[Any]:
    if not isinstance(items, list):
        return []
    return [
        item.model_dump(mode="json") if hasattr(item, "model_dump") else item
        for item in items
    ]


def build_agent_input(
    task: Task,
    request: BusinessRequest,
    request_id: str,
    context: Optional[dict[str, Any]] = None,
    data_references: Optional[list[str]] = None,
) -> AgentInput:

    built_context = dict(context) if context else {}
    if request.time_period and "time_period" not in built_context:
        built_context["time_period"] = request.time_period

    return AgentInput(
        request_id=request_id,
        task_id=task.task_id,
        task_type=task.required_capability,
        task_description=task.description,
        user_request=request.user_query,
        objective=request.objective,
        time_period=request.time_period,
        context=built_context,
        data_references=data_references or [],
        constraints=request.constraints,
        agent_name=task.assigned_agent
    )


def extract_agent_data(
    agent_results: dict[str, Any]
) -> dict[str, Any]:

    extracted_data = {}

    for task_id, result in agent_results.items():
        if isinstance(result, dict):
            agent_name = result.get("agent_name", "UnknownAgent")
            status = result.get("status", "failed")
            data = result.get("data", {})
            summary = result.get("summary", "")
            metrics = result.get("metrics", {})
            findings = _dump_items(result.get("findings", []))
            recommendations = _dump_items(result.get("recommendations", []))
        else:
            agent_name = result.agent_name
            status = result.status
            data = result.data
            summary = getattr(result, "summary", "")
            metrics = getattr(result, "metrics", {})
            findings = _dump_items(getattr(result, "findings", []))
            recommendations = _dump_items(getattr(result, "recommendations", []))

        extracted_data.setdefault(agent_name, []).append({
            "task_id": task_id,
            "status": status,
            "data": data,
            "summary": summary,
            "metrics": metrics,
            "findings": findings,
            "recommendations": recommendations,
        })

    return extracted_data


def extract_historical_data(
    agent_results: dict[str, Any]
) -> dict[str, Any]:
    """
    Extract historical data explicitly provided by department agents.

    Each agent should place its historical time-series data
    under the 'historical_data' key inside AgentOutput.data.
    If not present in data, checks AgentOutput.metrics for
    'historical_data' or 'monthly_trends'.
    """

    historical_data = {}

    for task_id, result in agent_results.items():
        if isinstance(result, dict):
            agent_name = result.get("agent_name", "UnknownAgent")
            status = result.get("status", "failed")
            agent_data = result.get("data", {})
            agent_metrics = result.get("metrics", {})
        else:
            agent_name = result.agent_name
            status = result.status
            agent_data = result.data
            agent_metrics = getattr(result, "metrics", {})

        series = None
        if isinstance(agent_data, dict) and "historical_data" in agent_data:
            series = agent_data["historical_data"]
        elif isinstance(agent_metrics, dict):
            if "historical_data" in agent_metrics:
                series = agent_metrics["historical_data"]
            elif "monthly_trends" in agent_metrics:
                series = agent_metrics["monthly_trends"]

        if series is None:
            continue

        historical_data.setdefault(
            agent_name, []
        ).append({
            "task_id": task_id,
            "status": status,
            "data": series
        })

    return historical_data


def build_prediction_input(
    request: BusinessRequest,
    request_id: str,
    agent_results: dict[str, Any],
) -> PredictionInput:

    extracted_data = extract_agent_data(agent_results)

    historical_data = extract_historical_data(agent_results)

    return PredictionInput(
        request_id=request_id,
        user_query=request.user_query,
        objective=request.objective,
        time_period=request.time_period,
        forecast_targets=request.forecast_targets,
        forecast_frequency=request.forecast_frequency,
        agent_results=extracted_data,
        historical_data=historical_data
    )


def build_optimization_input(
    request: BusinessRequest,
    request_id: str,
    agent_results: dict[str, Any],
    prediction_results: Optional[dict[str, Any]] = None,
) -> OptimizationInput:

    extracted_data = extract_agent_data(agent_results)

    return OptimizationInput(
        request_id=request_id,
        objective=request.objective,
        constraints=request.constraints,
        decision_variables=request.decision_variables,
        agent_results=extracted_data,
        prediction_results=prediction_results or {}
    )
