
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.agents.marketing.tool_registry import (
    MARKETING_TOOLS,
    ToolDefinition,
    get_tool_definition,
    get_available_tools,
    get_tool_schemas,
    execute_tool,
)
from app.agents.marketing.tool_schemas import (
    CampaignPerformanceInput,
)


# --------------------------------------------------
# Registry Structure
# --------------------------------------------------

def test_registry_contains_all_marketing_tools():
    expected_tools = {
        "get_campaign_performance",
        "compare_marketing_channels",
        "evaluate_marketing_campaigns",
        "get_customer_acquisition_insights",
        "get_marketing_budget_recommendations",
    }

    assert set(MARKETING_TOOLS.keys()) == expected_tools


@pytest.mark.parametrize("tool_name", list(MARKETING_TOOLS.keys()))
def test_registered_tool_definition_is_complete(tool_name):
    definition = MARKETING_TOOLS[tool_name]

    assert isinstance(definition, ToolDefinition)
    assert definition.name == tool_name
    assert isinstance(definition.description, str)
    assert definition.description.strip()
    assert callable(definition.function)
    assert hasattr(definition.input_schema, "model_validate")


# --------------------------------------------------
# get_tool_definition
# --------------------------------------------------

def test_get_tool_definition_returns_correct_tool():
    definition = get_tool_definition("get_campaign_performance")

    assert definition.name == "get_campaign_performance"
    assert definition.input_schema is CampaignPerformanceInput


def test_get_tool_definition_rejects_unknown_tool():
    with pytest.raises(ValueError, match="Unknown marketing tool"):
        get_tool_definition("unknown_tool")


# --------------------------------------------------
# get_available_tools
# --------------------------------------------------

def test_get_available_tools_returns_all_registered_tools():
    available_tools = get_available_tools()

    assert len(available_tools) == len(MARKETING_TOOLS)
    assert all(isinstance(tool, ToolDefinition) for tool in available_tools)

    available_names = {tool.name for tool in available_tools}
    assert available_names == set(MARKETING_TOOLS.keys())


# --------------------------------------------------
# get_tool_schemas
# --------------------------------------------------

def test_get_tool_schemas_returns_all_tools():
    schemas = get_tool_schemas()

    assert len(schemas) == len(MARKETING_TOOLS)

    schema_names = {schema["name"] for schema in schemas}
    assert schema_names == set(MARKETING_TOOLS.keys())


@pytest.mark.parametrize("tool_name", list(MARKETING_TOOLS.keys()))
def test_exported_schema_matches_registered_definition(tool_name):
    exported_schemas = get_tool_schemas()

    exported_schema = next(
        schema for schema in exported_schemas
        if schema["name"] == tool_name
    )

    definition = get_tool_definition(tool_name)

    assert exported_schema["name"] == definition.name
    assert exported_schema["description"] == definition.description
    assert exported_schema["parameters"] == (
        definition.input_schema.model_json_schema()
    )


def test_exported_schemas_have_expected_structure():
    schemas = get_tool_schemas()

    for schema in schemas:
        assert set(schema.keys()) == {
            "name",
            "description",
            "parameters",
        }


# --------------------------------------------------
# execute_tool
# --------------------------------------------------

def test_execute_tool_calls_registered_function(monkeypatch):
    mock_function = Mock(
        return_value={"status": "success", "data": {"roas": 4.2}}
    )

    original_definition = get_tool_definition(
        "get_campaign_performance"
    )

    test_definition = ToolDefinition(
        name=original_definition.name,
        description=original_definition.description,
        function=mock_function,
        input_schema=original_definition.input_schema,
    )

    monkeypatch.setitem(
        MARKETING_TOOLS,
        "get_campaign_performance",
        test_definition,
    )

    result = execute_tool(
        "get_campaign_performance",
        {"campaign_id": "CMP_001"},
    )

    assert result == {
        "status": "success",
        "data": {"roas": 4.2},
    }

    mock_function.assert_called_once_with(
        campaign_id="CMP_001"
    )


def test_execute_tool_passes_only_provided_arguments(monkeypatch):
    mock_function = Mock(return_value={"status": "success"})

    original_definition = get_tool_definition(
        "get_campaign_performance"
    )

    test_definition = ToolDefinition(
        name=original_definition.name,
        description=original_definition.description,
        function=mock_function,
        input_schema=original_definition.input_schema,
    )

    monkeypatch.setitem(
        MARKETING_TOOLS,
        "get_campaign_performance",
        test_definition,
    )

    execute_tool(
        "get_campaign_performance",
        {"campaign_id": "CMP_001"},
    )

    # Optional fields not provided by the caller should not be passed.
    mock_function.assert_called_once_with(
        campaign_id="CMP_001"
    )


def test_execute_tool_rejects_invalid_arguments(monkeypatch):
    mock_function = Mock()

    original_definition = get_tool_definition(
        "get_campaign_performance"
    )

    test_definition = ToolDefinition(
        name=original_definition.name,
        description=original_definition.description,
        function=mock_function,
        input_schema=original_definition.input_schema,
    )

    monkeypatch.setitem(
        MARKETING_TOOLS,
        "get_campaign_performance",
        test_definition,
    )

    with pytest.raises(ValidationError):
        execute_tool(
            "get_campaign_performance",
            {"campaign_id": ""},
        )

    # The function must not execute if validation fails.
    mock_function.assert_not_called()


def test_execute_tool_rejects_unknown_tool():
    with pytest.raises(ValueError, match="Unknown marketing tool"):
        execute_tool("unknown_tool", {})


def test_execute_tool_propagates_function_errors(monkeypatch):
    mock_function = Mock(
        side_effect=RuntimeError("Tool execution failed")
    )

    original_definition = get_tool_definition(
        "get_campaign_performance"
    )

    test_definition = ToolDefinition(
        name=original_definition.name,
        description=original_definition.description,
        function=mock_function,
        input_schema=original_definition.input_schema,
    )

    monkeypatch.setitem(
        MARKETING_TOOLS,
        "get_campaign_performance",
        test_definition,
    )

    with pytest.raises(RuntimeError, match="Tool execution failed"):
        execute_tool(
            "get_campaign_performance",
            {"campaign_id": "CMP_001"},
        )

    mock_function.assert_called_once()
