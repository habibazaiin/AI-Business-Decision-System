
from unittest.mock import MagicMock

import pytest

from app.agents.marketing.agent import MarketingAgent
from app.agents.marketing.harness import HarnessResult
from app.agents.marketing.prompts import MARKETING_SYSTEM_PROMPT
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentOutput


@pytest.fixture
def agent_input():
    return AgentInput(
        request_id="REQ_001",
        task_id="TASK_001",
        task_type="campaign_performance_analysis",
        task_description="Analyze campaign performance.",
        user_request="Analyze campaign CMP_001.",
        objective="Evaluate marketing performance.",
        context={"campaign_id": "CMP_001"},
        data_references=[],
        constraints={},
        agent_name="MarketingAgent",
    )


@pytest.fixture
def harness_result():
    return HarnessResult(
        final_response="Campaign CMP_001 achieved a ROAS of 4.2.",
        tool_calls=[
            {
                "tool_call_id": "call_001",
                "tool_name": "get_campaign_performance",
                "arguments": {"campaign_id": "CMP_001"},
                "result": {"status": "success"},
            }
        ],
        iterations=2,
    )


@pytest.fixture
def structured_agent_output():
    return AgentOutput(
        request_id="WRONG_REQUEST",
        task_id="WRONG_TASK",
        agent_name="WrongAgent",
        status="completed",
        summary="Campaign performance analyzed.",
        metrics={"roas": 4.2},
        findings=[],
        recommendations=[],
    )


def test_agent_initializes_with_injected_dependencies():
    llm = MagicMock()
    harness = MagicMock()

    agent = MarketingAgent(llm=llm, harness=harness)

    assert agent.llm is llm
    assert agent.harness is harness
    assert agent.name == "MarketingAgent"


def test_run_executes_harness_with_correct_input_and_prompt(
    agent_input,
    harness_result,
):
    llm = MagicMock()
    harness = MagicMock()
    harness.run.return_value = harness_result

    agent = MarketingAgent(llm=llm, harness=harness)

    agent.run(agent_input)

    harness.run.assert_called_once_with(
        agent_input=agent_input,
        system_prompt=MARKETING_SYSTEM_PROMPT,
    )


def test_run_returns_structured_agent_output(
    agent_input,
    harness_result,
    structured_agent_output,
):
    llm = MagicMock()
    harness = MagicMock()
    harness.run.return_value = harness_result

    llm.with_structured_output.return_value.invoke.return_value = (
        structured_agent_output
    )

    agent = MarketingAgent(llm=llm, harness=harness)

    result = agent.run(agent_input)

    assert isinstance(result, AgentOutput)
    assert result.status == "completed"
    assert result.summary == "Campaign performance analyzed."
    assert result.metrics == {"roas": 4.2}


def test_run_preserves_trusted_identity_fields(
    agent_input,
    harness_result,
    structured_agent_output,
):
    llm = MagicMock()
    harness = MagicMock()
    harness.run.return_value = harness_result

    llm.with_structured_output.return_value.invoke.return_value = (
        structured_agent_output
    )

    agent = MarketingAgent(llm=llm, harness=harness)

    result = agent.run(agent_input)

    assert result.request_id == agent_input.request_id
    assert result.task_id == agent_input.task_id
    assert result.agent_name == agent_input.agent_name


def test_run_preserves_harness_execution_information(
    agent_input,
    harness_result,
    structured_agent_output,
):
    llm = MagicMock()
    harness = MagicMock()
    harness.run.return_value = harness_result

    llm.with_structured_output.return_value.invoke.return_value = (
        structured_agent_output
    )

    agent = MarketingAgent(llm=llm, harness=harness)

    result = agent.run(agent_input)

    assert result.data["tool_calls"] == harness_result.tool_calls
    assert result.data["final_response"] == harness_result.final_response


def test_run_returns_failed_output_when_harness_fails(agent_input):
    llm = MagicMock()
    harness = MagicMock()
    harness.run.side_effect = RuntimeError("Harness execution error")

    agent = MarketingAgent(llm=llm, harness=harness)

    result = agent.run(agent_input)

    assert isinstance(result, AgentOutput)
    assert result.status == "failed"
    assert result.request_id == agent_input.request_id
    assert result.task_id == agent_input.task_id
    assert result.agent_name == agent_input.agent_name

    assert len(result.errors) == 1
    assert result.errors[0].code == "HARNESS_EXECUTION_FAILED"
    assert result.errors[0].message == "Harness execution error"


def test_run_returns_partial_output_when_structured_formatting_fails(
    agent_input,
    harness_result,
):
    llm = MagicMock()
    harness = MagicMock()
    harness.run.return_value = harness_result

    llm.with_structured_output.side_effect = RuntimeError(
        "Structured output error"
    )

    agent = MarketingAgent(llm=llm, harness=harness)

    result = agent.run(agent_input)

    assert isinstance(result, AgentOutput)
    assert result.status == "partial"

    assert result.request_id == agent_input.request_id
    assert result.task_id == agent_input.task_id
    assert result.agent_name == agent_input.agent_name

    assert result.summary == harness_result.final_response
    assert result.data["tool_calls"] == harness_result.tool_calls
    assert result.data["final_response"] == harness_result.final_response

    assert len(result.errors) == 1
    assert result.errors[0].code == "OUTPUT_FORMATTING_FAILED"
    assert result.errors[0].message == "Structured output error"


def test_run_validates_dict_returned_by_structured_output(
    agent_input,
    harness_result,
):
    llm = MagicMock()
    harness = MagicMock()
    harness.run.return_value = harness_result

    llm.with_structured_output.return_value.invoke.return_value = {
        "request_id": "REQ_001",
        "task_id": "TASK_001",
        "agent_name": "MarketingAgent",
        "status": "completed",
        "summary": "Campaign analyzed.",
        "data": {},
        "findings": [],
        "metrics": {"roas": 4.2},
        "assumptions": [],
        "risks": [],
        "recommendations": [],
        "errors": [],
    }

    agent = MarketingAgent(llm=llm, harness=harness)

    result = agent.run(agent_input)

    assert isinstance(result, AgentOutput)
    assert result.status == "completed"
    assert result.metrics == {"roas": 4.2}
    assert result.data["tool_calls"] == harness_result.tool_calls
