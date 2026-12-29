import json
from unittest.mock import MagicMock

import pytest

from app.contracts.supervisor_schemas import TaskPlan
from app.orchestration.llm_config import (
    enforce_context_window,
    estimate_tokens,
    get_context_window_config,
    invoke_structured_llm,
    validate_user_query_length,
)


class _FakeToolUseError(Exception):
    def __init__(self, message: str, body: dict | None = None):
        super().__init__(message)
        self.body = body


def test_invoke_structured_llm_happy_path():
    expected = TaskPlan(tasks=[])
    llm = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = expected
    llm.with_structured_output.return_value = structured

    result = invoke_structured_llm(llm, TaskPlan, "Plan tasks")

    assert result is expected
    llm.with_structured_output.assert_called_once_with(TaskPlan)
    structured.invoke.assert_called_once_with("Plan tasks")


def test_invoke_structured_llm_recovers_from_failed_generation():
    payload = {
        "tasks": [
            {
                "task_id": "T1",
                "description": "Analyze last Ramadan marketing campaign.",
                "required_capability": "campaign_performance_analysis",
                "assigned_agent": None,
                "dependencies": [],
                "status": "pending",
            },
            {
                "task_id": "T2",
                "description": "Assess financial feasibility.",
                "required_capability": "financial_feasibility_assessment",
                "assigned_agent": None,
                "dependencies": ["T1"],
                "status": "pending",
            },
        ]
    }
    err = _FakeToolUseError(
        "Error code: 400 - tool_use_failed: Tool choice is required, but model did not call a tool",
        body={
            "error": {
                "message": "Tool choice is required, but model did not call a tool",
                "code": "tool_use_failed",
                "failed_generation": json.dumps(payload),
            }
        },
    )

    llm = MagicMock()
    structured = MagicMock()
    structured.invoke.side_effect = err
    llm.with_structured_output.return_value = structured

    result = invoke_structured_llm(llm, TaskPlan, "Plan tasks")

    assert isinstance(result, TaskPlan)
    assert [t.task_id for t in result.tasks] == ["T1", "T2"]
    assert result.tasks[1].dependencies == ["T1"]
    # Recovered without issuing a second LLM call
    llm.with_structured_output.assert_called_once_with(TaskPlan)


def test_invoke_structured_llm_recovers_wrapped_arguments_payload():
    wrapped = {
        "name": "TaskPlan",
        "arguments": {
            "tasks": [
                {
                    "task_id": "T1",
                    "description": "Check marketing budget.",
                    "required_capability": "budget_monitoring",
                    "assigned_agent": None,
                    "dependencies": [],
                    "status": "pending",
                }
            ]
        },
    }
    err = _FakeToolUseError(
        "tool_use_failed",
        body={
            "error": {
                "code": "tool_use_failed",
                "failed_generation": f"```json\n{json.dumps(wrapped)}\n```",
            }
        },
    )

    llm = MagicMock()
    structured = MagicMock()
    structured.invoke.side_effect = err
    llm.with_structured_output.return_value = structured

    result = invoke_structured_llm(llm, TaskPlan, "Plan tasks")

    assert isinstance(result, TaskPlan)
    assert len(result.tasks) == 1
    assert result.tasks[0].task_id == "T1"


def test_invoke_structured_llm_falls_back_to_json_mode():
    expected = TaskPlan(tasks=[])
    err = _FakeToolUseError(
        "tool_use_failed",
        body={
            "error": {
                "code": "tool_use_failed",
                "failed_generation": "not valid json at all",
            }
        },
    )

    first_structured = MagicMock()
    first_structured.invoke.side_effect = err
    json_mode_structured = MagicMock()
    json_mode_structured.invoke.return_value = expected

    llm = MagicMock()
    llm.with_structured_output.side_effect = [first_structured, json_mode_structured]

    result = invoke_structured_llm(llm, TaskPlan, "Plan tasks")

    assert result is expected
    assert llm.with_structured_output.call_count == 2
    assert llm.with_structured_output.call_args_list[1].kwargs == {"method": "json_mode"}
    assert "Return ONLY a valid JSON object" in json_mode_structured.invoke.call_args.args[0]


def test_invoke_structured_llm_reraises_non_tool_errors():
    llm = MagicMock()
    structured = MagicMock()
    structured.invoke.side_effect = RuntimeError("LLM down")
    llm.with_structured_output.return_value = structured

    with pytest.raises(RuntimeError, match="LLM down"):
        invoke_structured_llm(llm, TaskPlan, "Plan tasks")

    llm.with_structured_output.assert_called_once_with(TaskPlan)


def test_context_window_helpers(monkeypatch):
    monkeypatch.setenv("BASEER_MAX_CONTEXT_TOKENS", "6000")
    monkeypatch.setenv("BASEER_MAX_QUERY_CHARS", "2000")

    cfg = get_context_window_config()
    assert cfg["max_context_tokens"] == 6000
    assert cfg["max_query_chars"] == 2000
    assert cfg["max_prompt_chars"] == 24000

    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 400) == 100

    validate_user_query_length("a" * 2000)
    with pytest.raises(ValueError, match="Query is too long"):
        validate_user_query_length("a" * 2001)

    short = "hello world"
    assert enforce_context_window(short, max_tokens=10) == short

    long_prompt = "HEAD_" + ("x" * 1000) + "_TAIL"
    truncated = enforce_context_window(long_prompt, max_tokens=50)
    assert len(truncated) <= 200
    assert "HEAD_" in truncated
    assert "_TAIL" in truncated
    assert "truncated to fit context window" in truncated
