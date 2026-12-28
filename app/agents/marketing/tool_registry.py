
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel

from app.agents.marketing import tools
from app.agents.marketing.tool_schemas import (
    CampaignPerformanceInput,
    ChannelComparisonInput,
    CampaignEffectivenessInput,
    CustomerAcquisitionInput,
    BudgetRecommendationsInput,
)


@dataclass(frozen=True)
class ToolDefinition:
    """Defines a tool and the components required to execute it."""

    name: str
    description: str
    function: Callable[..., dict[str, Any]]
    input_schema: type[BaseModel]


# ---------------------------------------------------------
# Marketing Tool Registry
# ---------------------------------------------------------

MARKETING_TOOLS: dict[str, ToolDefinition] = {

    "get_campaign_performance": ToolDefinition(
        name="get_campaign_performance",
        description=(
            "Retrieve campaign performance and calculate marketing KPIs "
            "including ROAS, ROI, CAC, CTR, and conversion rate."
        ),
        function=tools.get_campaign_performance,
        input_schema=CampaignPerformanceInput,
    ),

    "compare_marketing_channels": ToolDefinition(
        name="compare_marketing_channels",
        description=(
            "Compare marketing channels using aggregated performance "
            "metrics such as ROAS, CAC, CTR, and conversion rate."
        ),
        function=tools.compare_marketing_channels,
        input_schema=ChannelComparisonInput,
    ),

    "evaluate_marketing_campaigns": ToolDefinition(
        name="evaluate_marketing_campaigns",
        description=(
            "Evaluate and rank all marketing campaigns, or campaigns "
            "within an optional date range or marketing channel. "
            "This tool does NOT accept campaign_id. "
            "For campaign-specific analysis, use get_campaign_performance "
            "and pass the campaign_id there."
        ),
        function=tools.evaluate_marketing_campaigns,
        input_schema=CampaignEffectivenessInput,
    ),

    "get_customer_acquisition_insights": ToolDefinition(
        name="get_customer_acquisition_insights",
        description=(
            "Analyze customer acquisition costs and compare "
            "customer acquisition performance across channels."
        ),
        function=tools.get_customer_acquisition_insights,
        input_schema=CustomerAcquisitionInput,
    ),

    "get_marketing_budget_recommendations": ToolDefinition(
        name="get_marketing_budget_recommendations",
        description=(
            "Generate preliminary marketing budget allocations "
            "based on historical channel ROAS."
        ),
        function=tools.get_marketing_budget_recommendations,
        input_schema=BudgetRecommendationsInput,
    ),
}


# ---------------------------------------------------------
# Registry Access
# ---------------------------------------------------------

def get_tool_definition(tool_name: str) -> ToolDefinition:
    """Retrieve a registered tool by its name."""

    tool_definition = MARKETING_TOOLS.get(tool_name)

    if tool_definition is None:
        raise ValueError(
            f"Unknown marketing tool: '{tool_name}'."
        )

    return tool_definition


def get_available_tools() -> list[ToolDefinition]:
    """Return all tools registered for the Marketing Agent."""

    return list(MARKETING_TOOLS.values())


# ---------------------------------------------------------
# Tool Schema Export
# ---------------------------------------------------------

def get_tool_schemas() -> list[dict[str, Any]]:
    """
    Export tool definitions in a provider-independent format.

    An LLM provider adapter can transform these definitions
    into the format required by its tool-calling API.
    """

    return [
        {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema.model_json_schema(),
        }
        for tool in MARKETING_TOOLS.values()
    ]


# ---------------------------------------------------------
# Tool Execution
# ---------------------------------------------------------

def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate tool arguments and execute the registered function.

    Validation errors and execution errors are propagated
    to the caller so the Agent Harness can handle them.
    """

    tool_definition = get_tool_definition(tool_name)

    validated_arguments = tool_definition.input_schema.model_validate(
        arguments
    )

    return tool_definition.function(
        **validated_arguments.model_dump(exclude_unset=True)
    )
