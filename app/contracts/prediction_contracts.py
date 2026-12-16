
from typing import Any, Optional
from pydantic import BaseModel, Field


class PredictionInput(BaseModel):

    request_id: str

    user_query: str

    objective: str

    time_period: Optional[str] = None

    agent_results: dict[str, Any] = Field(
        default_factory=dict
    )

    historical_data: dict[str, Any] = Field(
        default_factory=dict
    )


class PredictionOutput(BaseModel):

    request_id: str

    status: str

    forecasts: dict[str, Any] = Field(
        default_factory=dict
    )

    metrics: dict[str, Any] = Field(
        default_factory=dict
    )

    assumptions: list[str] = Field(
        default_factory=list
    )

    risks: list[str] = Field(
        default_factory=list
    )

    errors: list[str] = Field(
        default_factory=list
    )
