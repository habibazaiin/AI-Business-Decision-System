from pydantic import BaseModel, Field
from typing import Any


class AgentInput(BaseModel):
    request_id: str
    task_id: str
    task_type: str
    task_description: str = ""

    user_request: str
    objective: str

    context: dict[str, Any] = Field(default_factory=dict)
    data_references: list[str] = Field(default_factory=list)
    constraints: dict[str, Any] = Field(default_factory=dict)