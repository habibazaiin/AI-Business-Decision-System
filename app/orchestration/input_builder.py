from typing import Optional, Any

from app.contracts.agent_input import AgentInput
from app.contracts.supervisor_schemas import BusinessRequest, Task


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