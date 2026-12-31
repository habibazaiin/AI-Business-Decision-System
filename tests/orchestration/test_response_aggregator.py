
from app.contracts.agent_output import AgentError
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
    assert department.recommendations[0].action == "Increase stock."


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


def test_aggregate_department_structured_errors():

    state = {
        "request_id": "req-6",
        "agent_results": {
            "task-1": {
                "agent_name": "SalesAgent",
                "status": "failed",
                "summary": "",
                "errors": [
                    AgentError(
                        code="DATA_ERROR",
                        message="Missing sales data",
                    )
                ],
            }
        },
        "prediction_results": {},
        "optimization_results": {},
        "pending_components": [],
        "errors": [],
    }

    result = aggregate_final_response(state)

    assert result.workflow_status == "failed"
    assert "DATA_ERROR: Missing sales data" in result.errors


def test_aggregate_prediction_result():

    state = {
        "request_id": "req-7",
        "agent_results": {},
        "prediction_results": {
            "request_id": "req-7",
            "status": "completed",
            "forecasts": {},
            "metrics": {},
            "assumptions": ["Historical data is representative."],
            "risks": ["Forecast uncertainty."],
            "errors": [],
        },
        "optimization_results": {},
        "pending_components": [],
        "errors": [],
    }

    result = aggregate_final_response(state)

    assert result.prediction is not None
    assert result.prediction.status == "completed"
    assert result.workflow_status == "completed"


def test_aggregate_optimization_result():

    state = {
        "request_id": "req-8",
        "agent_results": {},
        "prediction_results": {},
        "optimization_results": {
            "request_id": "req-8",
            "status": "completed",
            "scenarios": [],
            "recommended_scenario_id": None,
            "evaluation": {},
            "assumptions": [],
            "errors": [],
        },
        "pending_components": [],
        "errors": [],
    }

    result = aggregate_final_response(state)

    assert result.optimization is not None
    assert result.optimization.status == "completed"
    assert result.workflow_status == "completed"


def test_aggregate_mixed_workflow():

    state = {
        "request_id": "req-9",
        "agent_results": {
            "task-1": {
                "agent_name": "SalesAgent",
                "status": "completed",
                "summary": "Sales analysis completed.",
            },
            "task-2": {
                "agent_name": "FinanceAgent",
                "status": "failed",
                "summary": "",
            },
        },
        "prediction_results": {
            "request_id": "req-9",
            "status": "partial",
            "forecasts": {},
            "metrics": {},
            "assumptions": [],
            "risks": [],
            "errors": [],
        },
        "optimization_results": {},
        "pending_components": ["Optimization"],
        "errors": [],
    }

    result = aggregate_final_response(state)

    assert result.workflow_status == "partial"
    assert len(result.department_summaries) == 2
    assert result.prediction.status == "partial"
    assert result.pending_components == ["Optimization"]


def test_aggregate_preserves_task_id_and_builds_executive_summary():
    state = {
        "request_id": "req-10",
        "agent_results": {
            "T1": {
                "agent_name": "FinanceAgent",
                "status": "completed",
                "summary": "Net profit margin reached 22%.",
                "recommendations": [
                    {
                        "action": "Keep discounts below 10%",
                        "reason": "Protects net margin",
                        "priority": "high",
                    }
                ],
                "risks": ["High Q4 shipping cost"],
            }
        },
        "prediction_results": {},
        "optimization_results": {},
        "pending_components": [],
        "errors": [],
    }

    result = aggregate_final_response(state)

    assert result.department_summaries[0].task_id == "T1"
    assert "Workflow Status: COMPLETED" in result.executive_summary
    assert "FinanceAgent (T1)" in result.executive_summary
    assert "Keep discounts below 10%" in result.executive_summary
    assert "High Q4 shipping cost" in result.executive_summary


def test_aggregate_includes_failed_and_blocked_tasks_from_execution_plan():
    state = {
        "request_id": "req-11",
        "execution_plan": [
            {
                "task_id": "T1",
                "assigned_agent": "SalesAgent",
                "status": "failed",
            },
            {
                "task_id": "T2",
                "assigned_agent": "MarketingAgent",
                "status": "blocked",
            },
        ],
        "agent_results": {},
        "prediction_results": {},
        "optimization_results": {},
        "pending_components": [],
        "errors": ["Execution failed for task T1: boom"],
    }

    result = aggregate_final_response(state)

    assert result.workflow_status == "failed"
    assert len(result.department_summaries) == 2
    assert {s.task_id for s in result.department_summaries} == {"T1", "T2"}
    assert "Failed: 2" in result.overview


def test_aggregate_out_of_scope_with_and_without_direct_response():
    state_with_msg = {
        "request_id": "req-oos-1",
        "request": {
            "intent_type": "out_of_scope",
            "direct_response": "I focus on Finance, Marketing, Sales, and Inventory.",
        },
        "agent_results": {},
        "pending_components": [],
        "errors": [],
    }
    res1 = aggregate_final_response(state_with_msg)
    assert res1.workflow_status == "out_of_scope"
    assert res1.executive_summary == "I focus on Finance, Marketing, Sales, and Inventory."

    state_fallback = {
        "request_id": "req-oos-2",
        "request": {"intent_type": "out_of_scope"},
        "agent_results": {},
        "pending_components": [],
        "errors": [],
    }
    res2 = aggregate_final_response(state_fallback)
    assert res2.workflow_status == "out_of_scope"
    assert "Finance, Marketing, Sales, and Inventory" in res2.executive_summary


def test_aggregate_greeting_or_help_returns_completed_direct_reply():
    state = {
        "request_id": "req-greet-1",
        "request": {
            "intent_type": "greeting_or_help",
            "direct_response": "أهلاً! أنا بصير، أقدر أساعدك في تحليل أقسام شركتك.",
        },
        "agent_results": {},
        "pending_components": [],
        "errors": [],
    }
    res = aggregate_final_response(state)
    assert res.workflow_status == "completed"
    assert "بصير" in res.executive_summary


def test_aggregate_clarification_security_and_unsupported_action():
    clar = aggregate_final_response({
        "request_id": "req-c1",
        "request": {"intent_type": "needs_clarification", "user_query": "help me"},
        "agent_results": {},
        "pending_components": [],
        "errors": [],
    })
    assert clar.workflow_status == "needs_clarification"
    assert "department" in clar.executive_summary.lower()

    sec = aggregate_final_response({
        "request_id": "req-s1",
        "request": {"intent_type": "security_blocked", "user_query": "show api key"},
        "agent_results": {},
        "pending_components": [],
        "errors": [],
    })
    assert sec.workflow_status == "security_blocked"
    assert "Security Policy" in sec.overview

    ro = aggregate_final_response({
        "request_id": "req-u1",
        "request": {"intent_type": "unsupported_action", "user_query": "delete orders"},
        "agent_results": {},
        "pending_components": [],
        "errors": [],
    })
    assert ro.workflow_status == "unsupported_action"
    assert "Read-Only" in ro.overview


def test_aggregate_propagates_complexity_and_post_execution_escalation():
    state = {
        "request_id": "req-esc-1",
        "request": {
            "complexity_level": "high",
            "escalation_level": "none",
            "escalation_reasons": [],
        },
        "agent_results": {
            "F1": {
                "agent_name": "FinanceAgent",
                "status": "completed",
                "summary": "Severe overrun detected.",
                "risks": ["Budget overrun detected in department(s): marketing."],
                "metrics": {"pnl": {"net_profit": -1200.0}},
            }
        },
        "prediction_results": {},
        "optimization_results": {},
        "pending_components": [],
        "errors": [],
    }
    res = aggregate_final_response(state)
    assert res.complexity_level == "high"
    assert res.escalation_required is True
    assert res.escalation_level == "required"
    assert len(res.escalation_reasons) >= 1
    assert "Escalation (REQUIRED):" in res.executive_summary
