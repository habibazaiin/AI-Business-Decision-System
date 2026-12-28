from unittest.mock import MagicMock

import pytest

from app.contracts.supervisor_schemas import BusinessRequest
from app.orchestration.request_understanding import understand_request


def _make_mock_llm(returned_request: BusinessRequest):
    llm = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = returned_request
    llm.with_structured_output.return_value = structured
    return llm, structured


def test_understand_request_rejects_empty_query():
    llm = MagicMock()
    with pytest.raises(ValueError, match="user_query cannot be empty"):
        understand_request(llm, "   ")


def test_understand_request_preserves_original_user_query():
    original_query = "Analyze Q4 revenue and forecast next 3 months."
    mock_result = BusinessRequest(
        user_query="ALTERED QUERY BY LLM",
        objective="Analyze revenue and forecast demand.",
        departments=["Finance", "Sales"],
        requires_prediction=True,
        forecast_targets=["revenue"],
        forecast_frequency="monthly",
    )
    llm, _ = _make_mock_llm(mock_result)

    result = understand_request(llm, original_query)
    assert result.user_query == original_query


def test_prompt_includes_prediction_and_optimization_fields():
    mock_result = BusinessRequest(
        user_query="Optimize budget.",
        objective="Maximize profit.",
    )
    llm, structured = _make_mock_llm(mock_result)

    understand_request(llm, "Optimize budget.")
    prompt = structured.invoke.call_args.args[0]

    assert "forecast_targets" in prompt
    assert "forecast_frequency" in prompt
    assert "decision_variables" in prompt
    assert "Historical Workflow Context" not in prompt


def test_prompt_includes_memory_context_only_when_resolved():
    mock_result = BusinessRequest(
        user_query="Continue Q3 analysis.",
        objective="Update Q3 insights.",
    )
    llm, structured = _make_mock_llm(mock_result)

    # Non-resolved should not inject historical block
    understand_request(
        llm,
        "Continue Q3 analysis.",
        memory_context={"resolution_status": "not_found", "memories": []},
    )
    prompt_unresolved = structured.invoke.call_args.args[0]
    assert "Historical Workflow Context" not in prompt_unresolved

    # Resolved with memories should inject historical block
    understand_request(
        llm,
        "Continue Q3 analysis.",
        memory_context={
            "resolution_status": "resolved",
            "memories": [{"memory": {"content": "Q3 net margin was 18%."}}],
        },
    )
    prompt_resolved = structured.invoke.call_args.args[0]
    assert "Historical Workflow Context" in prompt_resolved
    assert "Q3 net margin was 18%." in prompt_resolved


def test_prompt_compacts_large_resolved_memory_context():
    import json

    mock_result = BusinessRequest(
        user_query="Continue Q4 finance analysis.",
        objective="Follow up on Q4 profit margin.",
    )
    llm, structured = _make_mock_llm(mock_result)

    huge_content = json.dumps({
        "summary": "Q4 net profit margin reached 26.81%.",
        "status": "completed",
        "metrics": {"rows": ["z" * 200] * 250},
        "data": {"tool_calls": ["t" * 500] * 20},
    })
    assert len(huge_content) > 50000

    understand_request(
        llm,
        "Continue Q4 finance analysis.",
        memory_context={
            "resolution_status": "resolved",
            "memories": [
                {
                    "memory": {
                        "memory_type": "department_result",
                        "user_query": "Analyze Q4 finances.",
                        "objective": "Check margin.",
                        "department": "Finance",
                        "agent_name": "FinanceAgent",
                        "content": huge_content,
                    },
                    "relevance_score": 0.92,
                }
            ],
        },
    )

    prompt = structured.invoke.call_args.args[0]
    assert len(prompt) < 6000
    assert "Q4 net profit margin reached 26.81%." in prompt
    assert "tool_calls" not in prompt
