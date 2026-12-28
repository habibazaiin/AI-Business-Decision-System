from pydantic import BaseModel
from typing import Any


class AgentInput(BaseModel):
    request_id: str
    task_id: str
    task_type: str
    task_description: str
    user_request: str
    objective: str
    context: dict[str, Any]
    data_references: list[str]
    constraints: dict[str, Any]
    agent_name: str