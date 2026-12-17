
from typing import Optional, Any

from app.contracts.agent_input import AgentInput
from app.contracts.supervisor_schemas import BusinessRequest, Task
from app.contracts.prediction_contracts import PredictionInput
from app.contracts.optimization_contracts import OptimizationInput


def build_agent_input(
    task: Task,
    request: BusinessRequest,
    request_id: str,
    context: Optional[dict[str, Any]] = None,
    data_references: Optional[list[str]] = None,
) -> AgentInput:

    return AgentInput(
        request_id=request_id,
        task_id=task.task_id,
        task_type=task.required_capability,
        task_description=task.description,
        user_request=request.user_query,
        objective=request.objective,
        context=context or {},
        data_references=data_references or [],
        constraints=request.constraints,
        agent_name=task.assigned_agent
    )


def extract_agent_data(
    agent_results: dict[str, Any]
) -> dict[str, Any]:

    extracted_data = {}

    for task_id, result in agent_results.items():

        extracted_data.setdefault(result.agent_name, []).append({
            "task_id": task_id,
            "status": result.status,
            "data": result.data
        })

    return extracted_data


def extract_historical_data(
    agent_results: dict[str, Any]
) -> dict[str, Any]:
    """
    Extract historical data explicitly provided by department agents.

    Each agent should place its historical time-series data
    under the 'historical_data' key inside AgentOutput.data.
    """

    historical_data = {}

    for task_id, result in agent_results.items():

        agent_data = result.data

        if not isinstance(agent_data, dict):
            continue

        if "historical_data" not in agent_data:
            continue

        historical_data.setdefault(
            result.agent_name, []
        ).append({
            "task_id": task_id,
            "status": result.status,
            "data": agent_data["historical_data"]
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
