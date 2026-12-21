
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic import model_validator


class BusinessMemory(BaseModel):
    """
    A persistent business memory record.
    """

    memory_id: str

    request_id: str

    memory_type: Literal[
        "business_request",
        "department_result",
        "prediction",
        "optimization",
        "business_decision",
        "final_summary",
    ]

    content: str

    user_query: str

    objective: str = ""

    department: str | None = None

    agent_name: str | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class MemorySearchResult(BaseModel):
    """
    A retrieved memory with its relevance score.
    """

    memory: BusinessMemory

    relevance_score: float = 0.0


class MemoryContext(BaseModel):
    query: str
    reference_detected: bool = False
    resolution_status: Literal[
        "not_needed", "resolved", "ambiguous", "not_found"
    ] = "not_needed"

    selected_request_id: str | None = None
    resolution_reason: str = ""

    memories: list[MemorySearchResult] = Field(default_factory=list)
    total_memories: int = 0


class MemoryResolutionDecision(BaseModel):

    status: Literal[
        "resolved",
        "ambiguous",
        "not_found",
    ]

    selected_request_id: str | None = None

    reason: str = ""

    @model_validator(mode="after")
    def validate_resolution(self):

        if self.status == "resolved":
            if not self.selected_request_id:
                raise ValueError(
                    "A resolved decision must include selected_request_id."
                )

        elif self.selected_request_id is not None:
            raise ValueError(
                "selected_request_id must only be set when status is resolved."
            )

        return self