
import pytest

from app.orchestration.response_aggregator import (
    aggregate_final_response,
)


def test_aggregate_empty_state():

    state = {
        "request_id": "req-1",
        "agent_results": {},
        "prediction_results": {},
        "optimization_results": {},
        "pending_components": [],
        "errors": [],
    }

    result = aggregate_final_response(state)

    assert result.request_id == "req-1"
    assert result.workflow_status == "partial"
    assert result.department_summaries == []
    assert result.prediction is None
    assert result.optimization is None


def test_aggregate_department_results():

    state = {
        "request_id": "req-2",
        "agent_results": {
            "task-1": {
                "request_id": "req-2",
                "task_id": "task-1",
                "agent_name": "SalesAgent",
                "status": "completed",
                "summary": "Sales increased.",
                "data": {"total_sales": 50000},
                "findings": [],
                "metrics": {"growth": 0.15},
                "assumptions": ["Sales data is accurate."],
                "risks": ["Seasonal variation."],
                "recommendations": [
                    {
                        "action": "Increase stock.",
                        "reason": "Demand increased.",
                        "priority": "high",
                    }
                ],
                "errors": [],
            }
        },
        "prediction_results": {},
        "optimization_results": {},
        "pending_components": [],
        "errors": [],
    }

    result = aggregate_final_response(state)

    assert result.workflow_status == "completed"
    assert len(result.department_summaries) == 1

    department = result.department_summaries[0]

    assert department.agent_name == "SalesAgent"
    assert department.status == "completed"
    assert department.metrics["growth"] == 0.15
    assert department.assumptions == [
        "Sales data is accurate."
    ]


def test_aggregate_partial_workflow():

    state = {
        "request_id": "req-3",
        "agent_results": {
            "task-1": {
                "agent_name": "SalesAgent",
                "status": "completed",
                "summary": "Sales analysis completed.",
            }
        },
        "prediction_results": {},
        "optimization_results": {},
        "pending_components": ["Prediction", "Optimization"],
        "errors": [],
    }

    result = aggregate_final_response(state)

    assert result.workflow_status == "partial"
    assert result.pending_components == [
        "Prediction",
        "Optimization",
    ]


def test_aggregate_failed_workflow():

    state = {
        "request_id": "req-4",
        "agent_results": {
            "task-1": {
                "agent_name": "SalesAgent",
                "status": "failed",
                "summary": "",
            }
        },
        "prediction_results": {},
        "optimization_results": {},
        "pending_components": [],
        "errors": ["SalesAgent execution failed."],
    }

    result = aggregate_final_response(state)

    assert result.workflow_status == "failed"
    assert "SalesAgent execution failed." in result.errors


def test_aggregate_deduplicates_errors_and_assumptions():

    state = {
        "request_id": "req-5",
        "agent_results": {
            "task-1": {
                "agent_name": "SalesAgent",
                "status": "completed",
                "summary": "Analysis completed.",
                "assumptions": ["Data is accurate."],
                "errors": [],
            },
            "task-2": {
                "agent_name": "FinanceAgent",
                "status": "completed",
                "summary": "Finance analysis completed.",
                "assumptions": ["Data is accurate."],
                "errors": [],
            },
        },
        "prediction_results": {},
        "optimization_results": {},
        "pending_components": [],
        "errors": ["A warning.", "A warning."],
    }

    result = aggregate_final_response(state)

    assert result.assumptions == ["Data is accurate."]
    assert result.errors == ["A warning."]
