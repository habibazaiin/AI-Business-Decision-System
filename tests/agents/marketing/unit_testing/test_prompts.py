
import pytest

from app.agents.marketing.prompts import MARKETING_SYSTEM_PROMPT


def test_marketing_system_prompt_is_not_empty():
    assert isinstance(MARKETING_SYSTEM_PROMPT, str)
    assert MARKETING_SYSTEM_PROMPT.strip()


def test_prompt_defines_marketing_agent_role():
    assert "Marketing Agent" in MARKETING_SYSTEM_PROMPT
    assert "not a general-purpose assistant" in MARKETING_SYSTEM_PROMPT


@pytest.mark.parametrize(
    "responsibility",
    [
        "Analyzing marketing campaign performance",
        "Calculating and interpreting marketing KPIs",
        "Evaluating campaign effectiveness",
        "Comparing marketing channels",
        "Analyzing customer acquisition performance",
        "Evaluating marketing budget allocation",
        "Providing actionable marketing recommendations",
    ],
)
def test_prompt_defines_core_responsibilities(responsibility):
    assert responsibility in MARKETING_SYSTEM_PROMPT


@pytest.mark.parametrize(
    "tool_name",
    [
        "get_campaign_performance",
        "compare_marketing_channels",
        "evaluate_marketing_campaigns",
        "get_customer_acquisition_insights",
        "get_marketing_budget_recommendations",
    ],
)
def test_prompt_documents_all_marketing_tools(tool_name):
    assert tool_name in MARKETING_SYSTEM_PROMPT


def test_prompt_enforces_tool_usage():
    assert "MUST use the available tools" in MARKETING_SYSTEM_PROMPT
    assert "Do not claim that a tool was executed unless it actually was." in (
        MARKETING_SYSTEM_PROMPT
    )


@pytest.mark.parametrize(
    "metric_definition",
    [
        "Attributed Revenue / Advertising Spend",
        "((Attributed Revenue - Advertising Spend) / Advertising Spend) * 100",
        "Advertising Spend / New Customers",
        "(Clicks / Impressions) * 100",
        "(Conversions / Clicks) * 100",
    ],
)
def test_prompt_contains_correct_metric_definitions(metric_definition):
    assert metric_definition in MARKETING_SYSTEM_PROMPT


@pytest.mark.parametrize(
    "limitation",
    [
        "not the same as true business profit ROI",
        "not necessarily blended CAC",
        "attributed revenue represents total business revenue",
        "historical performance does not guarantee",
    ],
)
def test_prompt_documents_metric_limitations(limitation):
    assert limitation in MARKETING_SYSTEM_PROMPT


def test_prompt_prevents_fabricated_data():
    assert "Never fabricate metrics" in MARKETING_SYSTEM_PROMPT
    assert "Do not make conclusions that go beyond what the data supports." in (
        MARKETING_SYSTEM_PROMPT
    )


def test_prompt_defines_recommendation_quality():
    assert "Specific and actionable." in MARKETING_SYSTEM_PROMPT
    assert "Supported by available evidence." in MARKETING_SYSTEM_PROMPT
    assert "Do not present correlation as causation." in MARKETING_SYSTEM_PROMPT


def test_prompt_defines_multi_agent_boundaries():
    assert "Do not make decisions on behalf of Finance, Sales" in (
        MARKETING_SYSTEM_PROMPT
    )
    assert "Respect the objective and constraints provided by the orchestrator." in (
        MARKETING_SYSTEM_PROMPT
    )


def test_prompt_defines_response_quality():
    assert "Clear, professional, and business-oriented." in (
        MARKETING_SYSTEM_PROMPT
    )
    assert "Honest about missing data, assumptions, and limitations." in (
        MARKETING_SYSTEM_PROMPT
    )
