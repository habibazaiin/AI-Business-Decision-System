
from typing import TypedDict, Any


class BusinessState(TypedDict, total=False):

    # Original user request
    user_query: str
    request_id: str

    # Request understanding
    request: dict[str, Any]

    # Department execution
    execution_plan: list[dict[str, Any]]
    selected_agents: list[str]
    agent_results: dict[str, Any]

    # Prediction component
    prediction_results: dict[str, Any]

    # OR optimization component
    optimization_results: dict[str, Any]
    scenarios: list[dict[str, Any]]

    # Final decision
    validation_results: dict[str, Any]
    final_response_data: dict[str, Any]
    final_response: str

    # Execution tracking
    pending_components: list[str]
    errors: list[str]

    # Future context
    memory_context: dict[str, Any]
