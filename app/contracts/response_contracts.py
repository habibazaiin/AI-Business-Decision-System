from typing import Any, Literal

from pydantic import BaseModel, Field

from app.contracts.agent_output import Finding, Recommendation
from app.contracts.prediction_contracts import PredictionOutput
from app.contracts.optimization_contracts import OptimizationOutput


class DepartmentSummary(BaseModel):
    agent_name: str

    task_id: str | None = None

    status: Literal["completed", "partial", "failed"]

    summary: str = ""

    findings: list[Finding] = Field(default_factory=list)

    metrics: dict[str, Any] = Field(default_factory=dict)

    recommendations: list[Recommendation] = Field(
        default_factory=list
    )

    assumptions: list[str] = Field(default_factory=list)

    risks: list[str] = Field(default_factory=list)

    errors: list[str] = Field(default_factory=list)


class FinalResponse(BaseModel):
    request_id: str

    workflow_status: Literal[
        "completed",
        "partial",
        "failed",
        "out_of_scope",
        "needs_clarification",
        "security_blocked",
        "unsupported_action",
    ]

    overview: str = ""

    executive_summary: str = ""

    department_summaries: list[DepartmentSummary] = Field(
        default_factory=list
    )

    prediction: PredictionOutput | None = None

    optimization: OptimizationOutput | None = None

    pending_components: list[str] = Field(
        default_factory=list
    )

    assumptions: list[str] = Field(default_factory=list)

    risks: list[str] = Field(default_factory=list)

    errors: list[str] = Field(default_factory=list)

    complexity_level: Literal["low", "medium", "high"] | None = None

    escalation_required: bool = False

    escalation_level: Literal["none", "advisory", "required"] = "none"

    escalation_reasons: list[str] = Field(default_factory=list)
