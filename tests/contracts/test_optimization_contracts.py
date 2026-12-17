
import pytest
from pydantic import ValidationError

from app.contracts.optimization_contracts import (
    OptimizationInput,
    OptimizationOutput,
    Scenario,
)


def test_valid_optimization_input():

    result = OptimizationInput(
        request_id="REQ-001",
        objective="Maximize profit",
        constraints={
            "budget": 100000,
            "capacity": 500,
        },
        decision_variables=[
            "production_quantity",
            "inventory_level",
        ],
    )

    assert result.objective == "Maximize profit"
    assert len(result.decision_variables) == 2


def test_valid_scenario():

    scenario = Scenario(
        scenario_id="A",
        name="Conservative",
        description="Low-risk strategy",
        decisions={
            "production_quantity": 1000,
        },
        objective_value=85000,
        feasible=True,
    )

    assert scenario.feasible is True
    assert scenario.scenario_id == "A"


def test_valid_optimization_output():

    result = OptimizationOutput(
        request_id="REQ-001",
        status="completed",
        scenarios=[
            Scenario(
                scenario_id="A",
                name="Conservative",
                description="Low-risk strategy",
                feasible=True,
            )
        ],
        recommended_scenario_id="A",
    )

    assert result.status == "completed"
    assert result.recommended_scenario_id == "A"


def test_recommended_scenario_must_exist():

    with pytest.raises(ValidationError):

        OptimizationOutput(
            request_id="REQ-001",
            status="completed",
            scenarios=[
                Scenario(
                    scenario_id="A",
                    name="Conservative",
                    description="Low-risk strategy",
                    feasible=True,
                )
            ],
            recommended_scenario_id="B",
        )


def test_recommended_scenario_must_be_feasible():

    with pytest.raises(ValidationError):

        OptimizationOutput(
            request_id="REQ-001",
            status="completed",
            scenarios=[
                Scenario(
                    scenario_id="A",
                    name="Aggressive",
                    description="High-risk strategy",
                    feasible=False,
                )
            ],
            recommended_scenario_id="A",
        )


def test_scenario_ids_must_be_unique():

    with pytest.raises(ValidationError):

        OptimizationOutput(
            request_id="REQ-001",
            status="completed",
            scenarios=[
                Scenario(
                    scenario_id="A",
                    name="Scenario A",
                    description="First",
                    feasible=True,
                ),
                Scenario(
                    scenario_id="A",
                    name="Scenario A duplicate",
                    description="Second",
                    feasible=True,
                ),
            ],
        )


def test_optimization_rejects_invalid_status():

    with pytest.raises(ValidationError):

        OptimizationOutput(
            request_id="REQ-001",
            status="success",
        )


def test_optimization_error_structure():

    result = OptimizationOutput(
        request_id="REQ-001",
        status="partial",
        errors=[
            {
                "code": "NO_FEASIBLE_SOLUTION",
                "message": "No feasible scenario was found.",
            }
        ],
    )

    assert result.errors[0].code == "NO_FEASIBLE_SOLUTION"
