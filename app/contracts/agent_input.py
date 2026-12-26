from typing import Any, Optional
from pydantic import BaseModel, Field


class AgentInput(BaseModel):
    request_id: str
    task_id: str
    task_type: str
    task_description: str
    user_request: str
    objective: str
    time_period: Optional[str] = None
    context: dict[str, Any] = Field(default_factory=dict)
    data_references: list[str] = Field(default_factory=list)
    constraints: dict[str, Any] = Field(default_factory=dict)
    agent_name: str = ""

