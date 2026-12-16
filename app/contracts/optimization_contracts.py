
from typing import Any, Literal

from pydantic import (
    BaseModel,
    Field,
    model_validator
)


class OptimizationInput(BaseModel):

    request_id: str

    objective: str

    # Business constraints
    constraints: dict[str, Any] = Field(
        default_factory=dict
    )

    # Decisions that the optimizer can control
    # Example: ["production_quantity", "inventory_level"]
    decision_variables: list[str] = Field(
        default_factory=list
    )

    # Results from department agents
    agent_results: dict[str, Any] = Field(
        default_factory=dict
    )

    # Prediction results, when available
    prediction_results: dict[str, Any] = Field(
        default_factory=dict
    )


class Scenario(BaseModel):

    scenario_id: str

    name: str

    description: str

    # Values selected for decision variables
    decisions: dict[str, Any] = Field(
        default_factory=dict
    )

    objective_value: float | None = None

    metrics: dict[str, Any] = Field(
        default_factory=dict
    )

    # Whether the scenario satisfies all hard constraints
    feasible: bool

    # Example: ["Budget constraint exceeded"]
    infeasibility_reasons: list[str] = Field(
        default_factory=list
    )

    # Example: {"budget_limit": true, "capacity_limit": false}
    constraint_results: dict[str, bool] = Field(
        default_factory=dict
    )


class OptimizationError(BaseModel):

    code: str

    message: str


class OptimizationOutput(BaseModel):

    request_id: str

    status: Literal[
        "completed",
        "partial",
        "failed"
    ]

    scenarios: list[Scenario] = Field(
        default_factory=list
    )

    recommended_scenario_id: str | None = None

    # Explanation and comparison of generated scenarios
    evaluation: dict[str, Any] = Field(
        default_factory=dict
    )

    assumptions: list[str] = Field(
        default_factory=list
    )

    errors: list[OptimizationError] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_scenarios(self):

        scenario_ids = [
            scenario.scenario_id
            for scenario in self.scenarios
        ]

        if len(scenario_ids) != len(set(scenario_ids)):
            raise ValueError(
                "Scenario IDs must be unique."
            )

        if self.recommended_scenario_id is not None:

            recommended = next(
                (
                    scenario
                    for scenario in self.scenarios
                    if scenario.scenario_id
                    == self.recommended_scenario_id
                ),
                None
            )

            if recommended is None:
                raise ValueError(
                    "Recommended scenario ID does not exist."
                )

            if not recommended.feasible:
                raise ValueError(
                    "Recommended scenario must be feasible."
                )

        return self
