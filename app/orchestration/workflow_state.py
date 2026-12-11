from typing import TypedDict, Any


class BusinessState(TypedDict, total=False):
    # User input
    user_query: str

    # Request understanding
    request: dict[str, Any]

    # Planning and routing
    execution_plan: list[dict[str, Any]]
    selected_agents: list[str]

    # Execution results
    agent_results: dict[str, Any]
    prediction_results: dict[str, Any]
    optimization_results: dict[str, Any]

    # Evaluation
    validation_results: dict[str, Any]
    scenarios: list[dict[str, Any]]

    # Final output
    final_response: str

    # Error tracking
    errors: list[str]