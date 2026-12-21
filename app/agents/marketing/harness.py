
import json
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.contracts.agent_input import AgentInput
from app.agents.marketing.tool_registry import get_tool_definition

import logging
from functools import wraps
from time import perf_counter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------
# Capability -> Allowed Tools
# ---------------------------------------------------------

CAPABILITY_TOOLS: dict[str, list[str]] = {
    "campaign_performance_analysis": [
        "get_campaign_performance",
        "evaluate_marketing_campaigns",
    ],
    "marketing_roi_roas_calculation": [
        "get_campaign_performance",
        "compare_marketing_channels",
    ],
    "customer_acquisition_cost_analysis": [
        "get_customer_acquisition_insights",
    ],
    "conversion_rate_analysis": [
        "get_campaign_performance",
    ],
    "channel_performance_comparison": [
        "compare_marketing_channels",
    ],
    "campaign_effectiveness_analysis": [
        "evaluate_marketing_campaigns",
        "get_campaign_performance",
    ],
    "marketing_budget_recommendations": [
        "get_marketing_budget_recommendations",
        "compare_marketing_channels",
    ],
    "customer_acquisition_insights": [
        "get_customer_acquisition_insights",
    ],
}


# ---------------------------------------------------------
# Harness Result
# ---------------------------------------------------------

@dataclass
class HarnessResult:
    final_response: str
    tool_calls: list[dict[str, Any]]
    iterations: int


# ---------------------------------------------------------
# Marketing Agent Harness
# ---------------------------------------------------------

class MarketingAgentHarness:

    def __init__(
        self,
        llm: BaseChatModel,
        max_iterations: int = 8,
    ):
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        self.llm = llm
        self.max_iterations = max_iterations

    # -----------------------------------------------------
    # Capability and Tool Selection
    # -----------------------------------------------------

    def _get_allowed_tool_names(
        self,
        task_type: str,
    ) -> list[str]:

        allowed_tools = CAPABILITY_TOOLS.get(task_type)

        if allowed_tools is None:
            raise ValueError(
                f"Unsupported Marketing Agent capability: {task_type}"
            )

        return allowed_tools

    
    def _wrap_tool_with_logging(self, definition):
        """Wrap a marketing tool with execution logs."""

        @wraps(definition.function)
        def logged_tool(*args, **kwargs):
            start_time = perf_counter()

            logger.info(
                "Tool execution started | tool=%s",
                definition.name,
            )

            try:
                result = definition.function(*args, **kwargs)

                duration = perf_counter() - start_time

                logger.info(
                    "Tool execution completed | tool=%s | duration=%.3fs",
                    definition.name,
                    duration,
                )

                return result

            except Exception:
                duration = perf_counter() - start_time

                logger.exception(
                    "Tool execution failed | tool=%s | duration=%.3fs",
                    definition.name,
                    duration,
                )
                raise

        return logged_tool


    def _build_tools(
        self,
        allowed_tool_names: list[str],
    ) -> list[StructuredTool]:

        tools = []

        for tool_name in allowed_tool_names:

            definition = get_tool_definition(tool_name)

            structured_tool = StructuredTool.from_function(
                func=self._wrap_tool_with_logging(definition),
                name=definition.name,
                description=definition.description,
                args_schema=definition.input_schema,
            )

            tools.append(structured_tool)

        return tools

    # -----------------------------------------------------
    # Agent Input
    # -----------------------------------------------------

    def _build_user_message(
        self,
        agent_input: AgentInput,
    ) -> str:

        task_context = {
            "request_id": agent_input.request_id,
            "task_id": agent_input.task_id,
            "task_type": agent_input.task_type,
            "task_description": agent_input.task_description,
            "user_request": agent_input.user_request,
            "objective": agent_input.objective,
            "context": agent_input.context,
            "data_references": agent_input.data_references,
            "constraints": agent_input.constraints,
        }

        return json.dumps(
            task_context,
            ensure_ascii=False,
            default=str,
        )

    # -----------------------------------------------------
    # Graph Construction
    # -----------------------------------------------------

    def _build_graph(
        self,
        tools: list[StructuredTool],
    ):

        # Bind the selected tools to the LLM.
        llm_with_tools = self.llm.bind_tools(tools)

        # LLM Node
        def call_llm(state: MessagesState):

            response = llm_with_tools.invoke(
                state["messages"]
            )

            return {
                "messages": [response]
            }

        # Tool Node
        tool_node = ToolNode(
            tools,
            handle_tool_errors=True,
        )

        # Build the graph
        builder = StateGraph(MessagesState)

        builder.add_node("llm", call_llm)
        builder.add_node("tools", tool_node)

        builder.add_edge(START, "llm")

        # If the LLM requests tools, execute them.
        # Otherwise, finish the graph.
        builder.add_conditional_edges(
            "llm",
            tools_condition,
            {
                "tools": "tools",
                END: END,
            },
        )

        # Return to the LLM after tool execution.
        builder.add_edge("tools", "llm")

        return builder.compile()

    # -----------------------------------------------------
    # Result Extraction
    # -----------------------------------------------------

    @staticmethod
    def _content_to_text(content: Any) -> str:

        if isinstance(content, str):
            return content

        if isinstance(content, list):

            text_parts = []

            for item in content:

                if isinstance(item, dict):
                    text_value = item.get("text")

                    if text_value:
                        text_parts.append(str(text_value))

            return "\n".join(text_parts)

        return str(content) if content is not None else ""

    def _build_harness_result(
        self,
        messages: list[Any],
    ) -> HarnessResult:

        ai_messages = [
            message
            for message in messages
            if isinstance(message, AIMessage)
        ]

        if not ai_messages:
            raise RuntimeError(
                "The LLM did not produce an AI response."
            )

        final_message = ai_messages[-1]

        final_response = self._content_to_text(
            final_message.content
        )

        if not final_response:
            raise RuntimeError(
                "The LLM returned an empty final response."
            )

        tool_results = {
            message.tool_call_id: message.content
            for message in messages
            if isinstance(message, ToolMessage)
        }

        tool_calls = []

        for message in ai_messages:

            for call in message.tool_calls:

                tool_calls.append({
                    "tool_call_id": call.get("id"),
                    "tool_name": call.get("name"),
                    "arguments": call.get("args", {}),
                    "result": tool_results.get(
                        call.get("id")
                    ),
                })

        return HarnessResult(
            final_response=final_response,
            tool_calls=tool_calls,
            iterations=len(ai_messages),
        )

    # -----------------------------------------------------
    # Public Execution Method
    # -----------------------------------------------------

    def run(
        self,
        agent_input: AgentInput,
        system_prompt: str,
    ) -> HarnessResult:

        # 1. Select tools based on the assigned capability.
        allowed_tool_names = self._get_allowed_tool_names(
            agent_input.task_type
        )
        logger.info(
            "Marketing Harness started | request_id=%s | task_type=%s | allowed_tools=%s",
            agent_input.request_id,
            agent_input.task_type,
            allowed_tool_names,
        )
        # 2. Convert registry definitions into LangChain tools.
        tools = self._build_tools(
            allowed_tool_names
        )
        # 3. Build the graph.
        graph = self._build_graph(tools)

        # 4. Prepare initial messages.
        initial_messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=self._build_user_message(agent_input)
            ),
        ]

        # 5. Execute the graph.
        result = graph.invoke(
            {
                "messages": initial_messages
            },
            config={
                "recursion_limit": self.max_iterations * 2
            },
        )

        # 6. Extract the final answer and execution history.
        harness_result = self._build_harness_result(
            result["messages"]
        )

        logger.info(
            "Marketing Harness completed | request_id=%s | iterations=%s | tool_calls=%s",
            agent_input.request_id,
            harness_result.iterations,
            len(harness_result.tool_calls),
        )

        return harness_result
