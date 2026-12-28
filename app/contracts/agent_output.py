
from pydantic import BaseModel, Field
from typing import Any, Literal


class Finding(BaseModel):
    title: str
    description: str

    evidence: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    action: str
    reason: str

    priority: Literal["low", "medium", "high"] = "medium"


class AgentError(BaseModel):
    code: str
    message: str


class AgentOutput(BaseModel):
    request_id: str
    task_id: str
    agent_name: str

    status: Literal["completed", "partial", "failed"]

    summary: str

    data: dict[str, Any] = Field(default_factory=dict)

    findings: list[Finding] = Field(default_factory=list)

    metrics: dict[str, Any] = Field(default_factory=dict)

    assumptions: list[str] = Field(default_factory=list)

    risks: list[str] = Field(default_factory=list)

    recommendations: list[Recommendation] = Field(
        default_factory=list
    )

    errors: list[AgentError] = Field(default_factory=list)