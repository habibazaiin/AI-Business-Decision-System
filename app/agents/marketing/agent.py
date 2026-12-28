
import json
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base_agent import BaseAgent
from app.agents.marketing.harness import (
    MarketingAgentHarness,
    HarnessResult,
)
from app.agents.marketing.llm import get_marketing_llm
from app.agents.marketing.prompts import MARKETING_SYSTEM_PROMPT

from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentOutput, AgentError

import logging

logger = logging.getLogger(__name__)


class MarketingAgent(BaseAgent):
    name = "MarketingAgent"

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        harness: MarketingAgentHarness | None = None,
        max_iterations: int = 8,
    ):
        # 1. Initialize the LLM.
        self.llm = llm or get_marketing_llm()

        # 2. Initialize the Harness.
        self.harness = harness or MarketingAgentHarness(
            llm=self.llm,
            max_iterations=max_iterations,
        )

    # -----------------------------------------------------
    # Output Formatting
    # -----------------------------------------------------

    def _format_agent_output(
        self,
        agent_input: AgentInput,
        harness_result: HarnessResult,
    ) -> AgentOutput:
        """
        Convert the HarnessResult into the shared AgentOutput contract.
        """

        output_llm = self.llm.with_structured_output(
            AgentOutput,
            method="json_schema",
        )

        formatting_context = {
            "request_id": agent_input.request_id,
            "task_id": agent_input.task_id,
            "agent_name": agent_input.agent_name,
            "task_type": agent_input.task_type,
            "task_description": agent_input.task_description,
            "objective": agent_input.objective,
            "user_request": agent_input.user_request,
            "final_response": harness_result.final_response,
            "tool_calls": harness_result.tool_calls,
        }

        messages = [
            SystemMessage(
                content=(
                    "You are a structured output formatter for the "
                    "Marketing Agent.\n\n"
                    "Convert the provided marketing analysis into the "
                    "required AgentOutput schema.\n\n"
                    "Rules:\n"
                    "- Preserve the original meaning of the analysis.\n"
                    "- Extract findings and recommendations only when "
                    "supported by the provided results.\n"
                    "- Never invent metrics or business facts.\n"
                    "- Put numerical marketing KPIs in the metrics field.\n"
                    "- Put relevant tool results in the data field.\n"
                    "- Include assumptions and limitations when relevant.\n"
                    "- Use the exact request_id, task_id, and agent_name "
                    "provided in the input.\n"
                    "- Set status to completed when the task is fulfilled.\n"
                    "- Set status to partial when the available data is "
                    "insufficient to fully answer the task."
                )
            ),
            HumanMessage(
                content=json.dumps(
                    formatting_context,
                    ensure_ascii=False,
                    default=str,
                )
            ),
        ]

        structured_output = output_llm.invoke(messages)

        if not isinstance(structured_output, AgentOutput):
            structured_output = AgentOutput.model_validate(
                structured_output
            )

        # Preserve the original execution information.
        output_data = dict(structured_output.data)

        output_data["tool_calls"] = harness_result.tool_calls
        output_data["final_response"] = harness_result.final_response

        # Identity fields come from the trusted AgentInput,
        # not from the LLM.
        return structured_output.model_copy(
            update={
                "request_id": agent_input.request_id,
                "task_id": agent_input.task_id,
                "agent_name": agent_input.agent_name,
                "data": output_data,
            }
        )

    # -----------------------------------------------------
    # Error Handling
    # -----------------------------------------------------

    def _build_failure_output(
        self,
        agent_input: AgentInput,
        error_code: str,
        error_message: str,
    ) -> AgentOutput:

        return AgentOutput(
            request_id=agent_input.request_id,
            task_id=agent_input.task_id,
            agent_name=agent_input.agent_name,
            status="failed",
            summary="Marketing Agent execution failed.",
            errors=[
                AgentError(
                    code=error_code,
                    message=error_message,
                )
            ],
        )

    # -----------------------------------------------------
    # Public Execution Method
    # -----------------------------------------------------

    
    def run(
        self,
        agent_input: AgentInput,
    ) -> AgentOutput:
        """
        Execute the Marketing Agent task and return AgentOutput.
        """

        logger.info(
            "Marketing Agent started | request_id=%s | task_id=%s | task_type=%s",
            agent_input.request_id,
            agent_input.task_id,
            agent_input.task_type,
        )

        # 1. Execute the Harness.
        try:
            harness_result = self.harness.run(
                agent_input=agent_input,
                system_prompt=MARKETING_SYSTEM_PROMPT,
            )

        except Exception:
            logger.exception(
                "Marketing Agent harness execution failed | request_id=%s | task_id=%s",
                agent_input.request_id,
                agent_input.task_id,
            )

            return self._build_failure_output(
                agent_input=agent_input,
                error_code="HARNESS_EXECUTION_FAILED",
                error_message="Marketing Agent harness execution failed.",
            )

        # 2. Convert the result into AgentOutput.
        try:
            output = self._format_agent_output(
                agent_input=agent_input,
                harness_result=harness_result,
            )

            logger.info(
                "Marketing Agent completed | request_id=%s | task_id=%s | status=%s",
                agent_input.request_id,
                agent_input.task_id,
                output.status,
            )

            return output

        except Exception:
            logger.exception(
                "Marketing Agent output formatting failed | request_id=%s | task_id=%s",
                agent_input.request_id,
                agent_input.task_id,
            )

            return AgentOutput(
                request_id=agent_input.request_id,
                task_id=agent_input.task_id,
                agent_name=agent_input.agent_name,
                status="partial",
                summary=harness_result.final_response,
                data={
                    "tool_calls": harness_result.tool_calls,
                    "final_response": harness_result.final_response,
                },
                assumptions=[
                    "The marketing analysis was generated, but it "
                    "could not be converted into the complete "
                    "structured output format."
                ],
                errors=[
                    AgentError(
                        code="OUTPUT_FORMATTING_FAILED",
                        message="Marketing Agent output formatting failed.",
                    )
                ],
            )
