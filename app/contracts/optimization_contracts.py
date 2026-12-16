
from typing import Any
from pydantic import BaseModel, Field


class OptimizationInput(BaseModel):

    request_id: str

    objective: str

    constraints: dict[str, Any] = Field(
        default_factory=dict
    )

    agent_results: dict[str, Any] = Field(
        default_factory=dict
    )

    prediction_results: dict[str, Any] = Field(
        default_factory=dict
    )


class Scenario(BaseModel):

    scenario_id: str

    name: str

    description: str

    decisions: dict[str, Any] = Field(
        default_factory=dict
    )

    objective_value: float | None = None

    metrics: dict[str, Any] = Field(
        default_factory=dict
    )

    feasible: bool


class OptimizationOutput(BaseModel):

    request_id: str

    status: str

    scenarios: list[Scenario] = Field(
        default_factory=list
    )

    recommended_scenario_id: str | None = None

    evaluation: dict[str, Any] = Field(
        default_factory=dict
    )

    assumptions: list[str] = Field(
        default_factory=list
    )

    errors: list[str] = Field(
        default_factory=list
    )
