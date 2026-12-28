
import json
from unittest.mock import Mock, MagicMock

import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from app.agents.marketing.harness import (
    CAPABILITY_TOOLS,
    HarnessResult,
    MarketingAgentHarness,
)
from app.agents.marketing.tool_registry import ToolDefinition
from app.agents.marketing.tool_schemas import CampaignPerformanceInput
from app.contracts.agent_input import AgentInput


def fake_campaign_tool(
    campaign_id: str | None = None,
    channel: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    return {
        "status": "success",
        "data": {"roas": 4.2},
    }

# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def agent_input():
    return AgentInput(
        request_id="REQ_001",
        task_id="TASK_001",
        task_type="campaign_performance_analysis",
        task_description="Analyze campaign performance.",
        user_request="Analyze campaign CMP_001.",
        objective="Evaluate campaign performance and identify insights.",
        context={"campaign_id": "CMP_001"},
        data_references=[],
        constraints={},
        agent_name="MarketingAgent",
    )


@pytest.fixture
def mock_llm():
    return MagicMock()


@pytest.fixture
def harness(mock_llm):
    return MarketingAgentHarness(llm=mock_llm)


# --------------------------------------------------
# Initialization
# --------------------------------------------------

def test_harness_initializes_with_default_iterations(mock_llm):
    harness = MarketingAgentHarness(llm=mock_llm)

    assert harness.llm is mock_llm
    assert harness.max_iterations == 8


def test_harness_accepts_custom_max_iterations(mock_llm):
    harness = MarketingAgentHarness(
        llm=mock_llm,
        max_iterations=5,
    )

    assert harness.max_iterations == 5


@pytest.mark.parametrize("invalid_iterations", [0, -1, -5])
def test_harness_rejects_invalid_max_iterations(
    mock_llm,
    invalid_iterations,
):
    with pytest.raises(
        ValueError,
        match="max_iterations must be at least 1",
    ):
        MarketingAgentHarness(
            llm=mock_llm,
            max_iterations=invalid_iterations,
        )


# --------------------------------------------------
# Capability and Tool Selection
# --------------------------------------------------

def test_get_allowed_tool_names_returns_correct_tools(harness):
    result = harness._get_allowed_tool_names(
        "campaign_performance_analysis"
    )

    assert result == [
        "get_campaign_performance",
        "evaluate_marketing_campaigns",
    ]


@pytest.mark.parametrize(
    "capability, expected_tools",
    list(CAPABILITY_TOOLS.items()),
)
def test_all_capabilities_have_registered_tools(
    harness,
    capability,
    expected_tools,
):
    result = harness._get_allowed_tool_names(capability)

    assert result == expected_tools
    assert len(result) > 0


def test_get_allowed_tool_names_rejects_unknown_capability(harness):
    with pytest.raises(
        ValueError,
        match="Unsupported Marketing Agent capability",
    ):
        harness._get_allowed_tool_names("unknown_capability")


# --------------------------------------------------
# Tool Construction
# --------------------------------------------------

def test_build_tools_creates_structured_tools(
    harness,
    monkeypatch,
):
    fake_function = Mock(return_value={"status": "success"})

    fake_definition = ToolDefinition(
        name="get_campaign_performance",
        description="Retrieve campaign performance.",
        function=fake_function,
        input_schema=CampaignPerformanceInput,
    )

    registry_mock = Mock(return_value=fake_definition)

    monkeypatch.setattr(
        "app.agents.marketing.harness.get_tool_definition",
        registry_mock,
    )

    result = harness._build_tools(
        ["get_campaign_performance"]
    )

    assert len(result) == 1
    assert result[0].name == "get_campaign_performance"
    assert result[0].description == "Retrieve campaign performance."

    registry_mock.assert_called_once_with(
        "get_campaign_performance"
    )


def test_build_tools_uses_schema_from_registry(
    harness,
    monkeypatch,
):
    fake_definition = ToolDefinition(
        name="get_campaign_performance",
        description="Retrieve campaign performance.",
        function=Mock(),
        input_schema=CampaignPerformanceInput,
    )

    monkeypatch.setattr(
        "app.agents.marketing.harness.get_tool_definition",
        Mock(return_value=fake_definition),
    )

    result = harness._build_tools(
        ["get_campaign_performance"]
    )

    assert result[0].args_schema is CampaignPerformanceInput


# --------------------------------------------------
# Agent Input Message
# --------------------------------------------------

def test_build_user_message_contains_agent_input_fields(
    harness,
    agent_input,
):
    result = harness._build_user_message(agent_input)

    payload = json.loads(result)

    assert payload["request_id"] == "REQ_001"
    assert payload["task_id"] == "TASK_001"
    assert payload["task_type"] == "campaign_performance_analysis"
    assert payload["task_description"] == "Analyze campaign performance."
    assert payload["user_request"] == "Analyze campaign CMP_001."
    assert payload["objective"] == (
        "Evaluate campaign performance and identify insights."
    )
    assert payload["context"] == {"campaign_id": "CMP_001"}
    assert payload["data_references"] == []
    assert payload["constraints"] == {}


def test_build_user_message_returns_valid_json(
    harness,
    agent_input,
):
    result = harness._build_user_message(agent_input)

    assert isinstance(result, str)
    assert isinstance(json.loads(result), dict)


# --------------------------------------------------
# Content Extraction
# --------------------------------------------------

@pytest.mark.parametrize(
    "content, expected",
    [
        ("Campaign analysis completed.", "Campaign analysis completed."),
        (
            [
                {"type": "text", "text": "Campaign performance"},
                {"type": "text", "text": "ROAS is 4.2"},
            ],
            "Campaign performance\nROAS is 4.2",
        ),
        (None, ""),
        (123, "123"),
        ([], ""),
    ],
)
def test_content_to_text(harness, content, expected):
    result = harness._content_to_text(content)

    assert result == expected


# --------------------------------------------------
# Harness Result Extraction
# --------------------------------------------------

def test_build_harness_result_extracts_final_response(harness):
    messages = [
        HumanMessage(content="Analyze campaign performance."),
        AIMessage(content="The campaign has a ROAS of 4.2."),
    ]

    result = harness._build_harness_result(messages)

    assert isinstance(result, HarnessResult)
    assert result.final_response == (
        "The campaign has a ROAS of 4.2."
    )
    assert result.tool_calls == []
    assert result.iterations == 1


def test_build_harness_result_extracts_tool_calls(harness):
    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_campaign_performance",
                    "args": {"campaign_id": "CMP_001"},
                    "id": "call_001",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content='{"status": "success", "roas": 4.2}',
            tool_call_id="call_001",
            name="get_campaign_performance",
        ),
        AIMessage(content="The campaign ROAS is 4.2."),
    ]

    result = harness._build_harness_result(messages)

    assert result.final_response == "The campaign ROAS is 4.2."
    assert result.iterations == 2

    assert len(result.tool_calls) == 1

    assert result.tool_calls[0]["tool_call_id"] == "call_001"
    assert result.tool_calls[0]["tool_name"] == (
        "get_campaign_performance"
    )
    assert result.tool_calls[0]["arguments"] == {
        "campaign_id": "CMP_001"
    }
    assert result.tool_calls[0]["result"] == (
        '{"status": "success", "roas": 4.2}'
    )


def test_build_harness_result_rejects_missing_ai_message(harness):
    messages = [
        HumanMessage(content="Analyze campaign performance.")
    ]

    with pytest.raises(
        RuntimeError,
        match="did not produce an AI response",
    ):
        harness._build_harness_result(messages)


def test_build_harness_result_rejects_empty_final_response(harness):
    messages = [
        AIMessage(content=""),
    ]

    with pytest.raises(
        RuntimeError,
        match="empty final response",
    ):
        harness._build_harness_result(messages)


# --------------------------------------------------
# Full Graph Execution
# --------------------------------------------------

def test_run_executes_tool_and_returns_final_response(
    harness,
    mock_llm,
    agent_input,
    monkeypatch,
):
    tool_execution = Mock(
        return_value={
            "status": "success",
            "data": {"roas": 4.2},
        }
    )

    fake_definition = ToolDefinition(
        name="get_campaign_performance",
        description="Retrieve campaign performance.",
        function=fake_campaign_tool,
        input_schema=CampaignPerformanceInput,
    )

    monkeypatch.setattr(
        "app.agents.marketing.harness.get_tool_definition",
        Mock(return_value=fake_definition),
    )

    tool_call_response = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_campaign_performance",
                "args": {"campaign_id": "CMP_001"},
                "id": "call_001",
                "type": "tool_call",
            }
        ],
    )

    final_response = AIMessage(
        content="Campaign CMP_001 achieved a ROAS of 4.2."
    )

    bound_llm = MagicMock()

    bound_llm.invoke.side_effect = [
        tool_call_response,
        final_response,
    ]

    mock_llm.bind_tools.return_value = bound_llm

    result = harness.run(
        agent_input=agent_input,
        system_prompt="You are a Marketing Agent.",
    )

    assert isinstance(result, HarnessResult)

    assert result.final_response == (
        "Campaign CMP_001 achieved a ROAS of 4.2."
    )

    assert result.iterations == 2
    assert len(result.tool_calls) == 1

    assert result.tool_calls[0]["tool_name"] == (
        "get_campaign_performance"
    )

    assert result.tool_calls[0]["arguments"] == {
        "campaign_id": "CMP_001"
    }

    mock_llm.bind_tools.assert_called_once()


def test_run_without_tool_call_returns_final_response(
    harness,
    mock_llm,
    agent_input,
    monkeypatch,
):
    # This capability selects get_campaign_performance.
    # The model does not request its execution in this test.
    fake_definition = ToolDefinition(
        name="get_campaign_performance",
        description="Retrieve campaign performance.",
        function=fake_campaign_tool,
        input_schema=CampaignPerformanceInput,
    )

    monkeypatch.setattr(
        "app.agents.marketing.harness.get_tool_definition",
        Mock(return_value=fake_definition),
    )

    bound_llm = MagicMock()

    bound_llm.invoke.return_value = AIMessage(
        content="Please provide a campaign ID."
    )

    mock_llm.bind_tools.return_value = bound_llm

    result = harness.run(
        agent_input=agent_input,
        system_prompt="You are a Marketing Agent.",
    )

    assert result.final_response == "Please provide a campaign ID."
    assert result.tool_calls == []
    assert result.iterations == 1

    bound_llm.invoke.assert_called_once()
