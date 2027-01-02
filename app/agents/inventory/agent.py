
import json
import re
import time
import traceback

from app.agents.base_agent import BaseAgent
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import (
    AgentOutput,
    AgentError,
    Finding,
    Recommendation,
)

from app.agents.inventory.config.logging import (
    extract_token_usage,
    extract_tool_call_details,
    log_inventory_execution,
)
from app.agents.inventory.graph import build_inventory_graph


class InventoryAgent(BaseAgent):

    name = "inventory_agent"

    CAPABILITY_TO_TOOL = {
        "stock_level_monitoring": "stock_level_monitoring_tool",
        "stockout_detection": "stockout_detection_tool",
        "overstock_detection": "overstock_detection_tool",
        "inventory_turnover_analysis": "inventory_turnover_analysis_tool",
        "reorder_point_monitoring": "reorder_point_monitoring_tool",
        "inventory_risk_assessment": "inventory_risk_assessment_tool",
        "warehouse_capacity_analysis": "warehouse_capacity_analysis_tool",
        "replenishment_requirement_analysis": (
            "replenishment_requirement_analysis_tool"
        ),
    }

    LLM_ERROR_MODULE_PREFIXES = (
        "groq",
        "langchain_groq",
        "openai",
        "httpx",
        "httpcore",
    )

    DB_ERROR_MODULE_PREFIXES = (
        "sqlalchemy",
        "psycopg",
        "psycopg2",
    )

    INVALID_TOOL_ARG_PATTERNS = (
        "error invoking tool",
        "validation error",
        "input should be",
        "invalid argument",
        "missing required",
        "unexpected keyword argument",
        "field required",
    )

    def __init__(self, graph=None):
        self.graph = (
            graph if graph is not None
            else build_inventory_graph()
        )

    @staticmethod
    def _iter_exception_chain(exc: Exception):
        seen: set[int] = set()
        current: BaseException | None = exc
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            yield current
            current = current.__cause__ or current.__context__

    @staticmethod
    def _sanitize_error_message(
        raw_message: str,
        fallback: str,
        max_length: int = 300,
    ) -> str:
        text = str(raw_message or "").strip()
        if not text:
            return fallback

        # Strip SQLAlchemy diagnostic SQL dumps and reference links
        text = re.sub(
            r"\[SQL:.*?\]",
            "[REDACTED_SQL]",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        text = re.sub(
            r"\(Background on this error at:.*?\)",
            "",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        # Redact connection strings, URLs, tokens, and credential assignments
        text = re.sub(
            r"(?:postgres(?:ql)?(?:\+\w+)?|https?)://\S+",
            "[REDACTED_URL]",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bBearer\s+\S+",
            "Bearer [REDACTED]",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\b(?:gsk|sk)-[A-Za-z0-9_\-]+\b",
            "[REDACTED_KEY]",
            text,
        )
        text = re.sub(
            r"\b(api[_-]?key|password|passwd|secret|token|authorization)"
            r"\s*[:=]\s*['\"]?[^\s,'\";}\]]+['\"]?",
            r"\1=[REDACTED]",
            text,
            flags=re.IGNORECASE,
        )

        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return fallback

        if len(text) > max_length:
            return text[: max_length - 3].rstrip() + "..."
        return text

    @classmethod
    def _classify_tool_message_error(cls, raw_error: str) -> str:
        lowered = raw_error.lower()
        if any(
            pattern in lowered
            for pattern in cls.INVALID_TOOL_ARG_PATTERNS
        ):
            return "INVALID_TOOL_ARGUMENTS"
        return "TOOL_EXECUTION_ERROR"

    @classmethod
    def _build_llm_error_message(cls, exc: Exception) -> str:
        chain = list(cls._iter_exception_chain(exc))
        names = " ".join(type(item).__name__.lower() for item in chain)
        combined = " ".join(str(item).lower() for item in chain)

        if (
            "ratelimit" in names
            or "429" in combined
            or "rate_limit" in combined
            or "rate limit" in combined
        ):
            return "LLM API rate limit exceeded. Please retry later."

        if (
            "authentication" in names
            or "401" in combined
            or "unauthorized" in combined
            or "invalid api key" in combined
        ):
            return (
                "LLM API authentication failed. "
                "Check provider credentials."
            )

        if "timeout" in names or "timed out" in combined:
            return "LLM API request timed out."

        if (
            "connection" in names
            or "connecterror" in names
            or "getaddrinfo" in combined
            or "connection" in combined
        ):
            return "LLM API connection failed."

        return f"LLM API request failed ({type(exc).__name__})."

    @classmethod
    def _build_database_error_message(cls, exc: Exception) -> str:
        chain = list(cls._iter_exception_chain(exc))
        names = " ".join(type(item).__name__.lower() for item in chain)
        combined = " ".join(str(item).lower() for item in chain)

        if "timeout" in names or "timed out" in combined:
            return (
                "Database query timed out during "
                "inventory data retrieval."
            )

        if (
            any(isinstance(item, ConnectionError) for item in chain)
            or "connection" in combined
            or "getaddrinfo" in combined
            or "could not connect" in combined
            or "failed to resolve" in combined
        ):
            return (
                "Database connection failed during "
                "inventory data retrieval."
            )

        return (
            "Database error occurred during inventory data retrieval "
            f"({type(exc).__name__})."
        )

    @classmethod
    def _classify_exception(
        cls,
        exc: Exception,
    ) -> tuple[str, str, str]:
        chain = list(cls._iter_exception_chain(exc))
        modules = [
            (type(item).__module__ or "").lower()
            for item in chain
        ]

        frames = traceback.extract_tb(exc.__traceback__)
        normalized_files = [
            frame.filename.replace("\\", "/").lower()
            for frame in frames
        ]

        is_llm_module = any(
            mod == prefix or mod.startswith(f"{prefix}.")
            for mod in modules
            for prefix in cls.LLM_ERROR_MODULE_PREFIXES
        )
        in_llm_node = any(
            frame.name == "call_llm"
            and frame.filename.replace("\\", "/")
            .lower()
            .endswith("app/agents/inventory/graph.py")
            for frame in frames
        )

        if is_llm_module or in_llm_node:
            return (
                "LLM_API_ERROR",
                "Inventory Agent LLM request failed.",
                cls._build_llm_error_message(exc),
            )

        is_db_module = any(
            mod == prefix or mod.startswith(f"{prefix}.")
            for mod in modules
            for prefix in cls.DB_ERROR_MODULE_PREFIXES
        )
        in_repo_or_db = any(
            "/app/agents/inventory/repositories/" in fname
            or fname.endswith("/app/data/db.py")
            for fname in normalized_files
        )
        in_tool_stack = any(
            "tool_node.py" in fname
            or "/app/agents/inventory/tools/" in fname
            or "/app/agents/inventory/services/" in fname
            or "/app/agents/inventory/repositories/" in fname
            for fname in normalized_files
        )

        if (
            is_db_module
            or in_repo_or_db
            or (
                in_tool_stack
                and any(
                    isinstance(item, (ConnectionError, TimeoutError))
                    for item in chain
                )
            )
        ):
            return (
                "DATABASE_ERROR",
                "Inventory Agent database access failed.",
                cls._build_database_error_message(exc),
            )

        if in_tool_stack:
            raw_detail = f"{type(exc).__name__}: {exc}"
            return (
                "TOOL_EXECUTION_ERROR",
                "Inventory tool execution failed.",
                cls._sanitize_error_message(
                    raw_detail,
                    fallback="An error occurred while executing the inventory tool.",
                ),
            )

        raw_detail = f"{type(exc).__name__}: {exc}"
        return (
            "INVENTORY_AGENT_EXECUTION_FAILED",
            "Inventory Agent execution failed.",
            cls._sanitize_error_message(
                raw_detail,
                fallback=(
                    "An error occurred while executing "
                    "the inventory workflow."
                ),
            ),
        )

    def _finalize_output(
        self,
        output: AgentOutput,
        *,
        agent_input: AgentInput,
        start_time: float,
        expected_tool: str | None,
        selected_tool: str | None = None,
        tool_args: dict | None = None,
        token_usage: dict[str, int] | None = None,
    ) -> AgentOutput:
        """Emit a safe JSONL execution log without ever modifying AgentOutput."""
        try:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            record_count = (
                output.metrics.get("record_count")
                if isinstance(output.metrics, dict)
                else None
            )
            first_error = output.errors[0] if output.errors else None
            log_inventory_execution(
                request_id=agent_input.request_id,
                task_id=agent_input.task_id,
                agent_name=self.name,
                task_type=agent_input.task_type,
                expected_tool=expected_tool,
                selected_tool=selected_tool,
                tool_args=tool_args,
                status=output.status,
                record_count=record_count,
                duration_ms=duration_ms,
                token_usage=token_usage,
                error_code=first_error.code if first_error else None,
                error_message=first_error.message if first_error else None,
            )
        except Exception:
            pass
        return output

    def run(self, agent_input: AgentInput) -> AgentOutput:

        start_time = time.perf_counter()
        selected_tool: str | None = None
        tool_args: dict | None = None
        token_usage: dict[str, int] | None = None

        # Fix 1: Validate capability before invoking the graph or LLM
        expected_tool = self.CAPABILITY_TO_TOOL.get(
            agent_input.task_type
        )
        if expected_tool is None:
            return self._finalize_output(
                AgentOutput(
                    request_id=agent_input.request_id,
                    task_id=agent_input.task_id,
                    agent_name=self.name,
                    status="failed",
                    summary="Unsupported inventory capability.",
                    errors=[
                        AgentError(
                            code="UNSUPPORTED_CAPABILITY",
                            message=(
                                f"Unsupported task type: "
                                f"{agent_input.task_type}"
                            )
                        )
                    ]
                ),
                agent_input=agent_input,
                start_time=start_time,
                expected_tool=None,
            )

        try:
            # Execute Inventory Graph
            graph_result = self.graph.invoke({
                "agent_input": agent_input,
                "messages": []
            })

            messages = graph_result.get("messages", [])
            selected_tool, tool_args = extract_tool_call_details(messages)
            token_usage = extract_token_usage(messages)

            # Find executed tool messages
            tool_messages = [
                message
                for message in messages
                if getattr(message, "type", None) == "tool"
            ]

            # No tool was executed
            if not tool_messages:
                final_message = (
                    messages[-1].content
                    if messages
                    else "No response received from the LLM."
                )

                return self._finalize_output(
                    AgentOutput(
                        request_id=agent_input.request_id,
                        task_id=agent_input.task_id,
                        agent_name=self.name,
                        status="partial",
                        summary=str(final_message),
                        errors=[
                            AgentError(
                                code="CAPABILITY_NOT_EXECUTED",
                                message=str(final_message)
                            )
                        ]
                    ),
                    agent_input=agent_input,
                    start_time=start_time,
                    expected_tool=expected_tool,
                    selected_tool=selected_tool,
                    tool_args=tool_args,
                    token_usage=token_usage,
                )

            tool_message = tool_messages[-1]
            selected_tool = getattr(tool_message, "name", selected_tool)

            # Validate that the executed tool is registered
            known_tools = set(self.CAPABILITY_TO_TOOL.values())

            if tool_message.name not in known_tools:
                return self._finalize_output(
                    AgentOutput(
                        request_id=agent_input.request_id,
                        task_id=agent_input.task_id,
                        agent_name=self.name,
                        status="failed",
                        summary="An unexpected inventory tool was executed.",
                        errors=[
                            AgentError(
                                code="UNEXPECTED_TOOL_EXECUTION",
                                message=(
                                    f"Unknown tool executed: "
                                    f"{tool_message.name}"
                                )
                            )
                        ]
                    ),
                    agent_input=agent_input,
                    start_time=start_time,
                    expected_tool=expected_tool,
                    selected_tool=selected_tool,
                    tool_args=tool_args,
                    token_usage=token_usage,
                )

            # Validate capability-tool matching
            if tool_message.name != expected_tool:
                return self._finalize_output(
                    AgentOutput(
                        request_id=agent_input.request_id,
                        task_id=agent_input.task_id,
                        agent_name=self.name,
                        status="failed",
                        summary=(
                            "The selected tool does not match "
                            "the assigned task."
                        ),
                        errors=[
                            AgentError(
                                code="TASK_TOOL_MISMATCH",
                                message=(
                                    f"Expected {expected_tool}, "
                                    f"but executed {tool_message.name}."
                                )
                            )
                        ]
                    ),
                    agent_input=agent_input,
                    start_time=start_time,
                    expected_tool=expected_tool,
                    selected_tool=selected_tool,
                    tool_args=tool_args,
                    token_usage=token_usage,
                )

            # Fix 2: Handle explicit ToolNode error ToolMessages before JSON parsing
            if getattr(tool_message, "status", None) == "error":
                raw_error = str(tool_message.content or "")
                error_code = self._classify_tool_message_error(raw_error)
                safe_message = self._sanitize_error_message(
                    raw_error,
                    fallback="Inventory tool execution returned an error.",
                )
                summary = (
                    "Inventory tool received invalid arguments."
                    if error_code == "INVALID_TOOL_ARGUMENTS"
                    else "Inventory tool execution failed."
                )
                return self._finalize_output(
                    AgentOutput(
                        request_id=agent_input.request_id,
                        task_id=agent_input.task_id,
                        agent_name=self.name,
                        status="failed",
                        summary=summary,
                        errors=[
                            AgentError(
                                code=error_code,
                                message=safe_message,
                            )
                        ],
                    ),
                    agent_input=agent_input,
                    start_time=start_time,
                    expected_tool=expected_tool,
                    selected_tool=selected_tool,
                    tool_args=tool_args,
                    token_usage=token_usage,
                )

            # Parse tool execution result (malformed JSON handled distinctly)
            content = tool_message.content

            if isinstance(content, dict):
                tool_data = content
            elif isinstance(content, str):
                try:
                    tool_data = json.loads(content)
                except json.JSONDecodeError:
                    return self._finalize_output(
                        AgentOutput(
                            request_id=agent_input.request_id,
                            task_id=agent_input.task_id,
                            agent_name=self.name,
                            status="failed",
                            summary="Inventory tool returned malformed JSON.",
                            errors=[
                                AgentError(
                                    code="INVALID_TOOL_OUTPUT",
                                    message=(
                                        f"Tool {tool_message.name} returned "
                                        f"non-JSON content."
                                    ),
                                )
                            ],
                        ),
                        agent_input=agent_input,
                        start_time=start_time,
                        expected_tool=expected_tool,
                        selected_tool=selected_tool,
                        tool_args=tool_args,
                        token_usage=token_usage,
                    )
            else:
                return self._finalize_output(
                    AgentOutput(
                        request_id=agent_input.request_id,
                        task_id=agent_input.task_id,
                        agent_name=self.name,
                        status="failed",
                        summary="Inventory tool returned an invalid payload.",
                        errors=[
                            AgentError(
                                code="INVALID_TOOL_OUTPUT",
                                message=(
                                    f"Tool {tool_message.name} returned an "
                                    f"unsupported payload type."
                                ),
                            )
                        ],
                    ),
                    agent_input=agent_input,
                    start_time=start_time,
                    expected_tool=expected_tool,
                    selected_tool=selected_tool,
                    tool_args=tool_args,
                    token_usage=token_usage,
                )

            if not isinstance(tool_data, dict):
                return self._finalize_output(
                    AgentOutput(
                        request_id=agent_input.request_id,
                        task_id=agent_input.task_id,
                        agent_name=self.name,
                        status="failed",
                        summary="Inventory tool returned an invalid payload.",
                        errors=[
                            AgentError(
                                code="INVALID_TOOL_OUTPUT",
                                message=(
                                    f"Tool {tool_message.name} result must be "
                                    f"a JSON object."
                                ),
                            )
                        ],
                    ),
                    agent_input=agent_input,
                    start_time=start_time,
                    expected_tool=expected_tool,
                    selected_tool=selected_tool,
                    tool_args=tool_args,
                    token_usage=token_usage,
                )

            record_count = tool_data.get("record_count", 0)

            # Capability-specific summary
            capability_summaries = {
                "stock_level_monitoring": "Stock level monitoring",
                "stockout_detection": "Stockout detection",
                "overstock_detection": "Overstock detection",
                "inventory_turnover_analysis": "Inventory turnover analysis",
                "reorder_point_monitoring": "Reorder point monitoring",
                "inventory_risk_assessment": "Inventory risk assessment",
                "warehouse_capacity_analysis": "Warehouse capacity analysis",
                "replenishment_requirement_analysis": (
                    "Replenishment requirement analysis"
                ),
            }

            capability_name = capability_summaries[
                agent_input.task_type
            ]

            if agent_input.task_type == "inventory_risk_assessment":
                structured_data = {
                    "record_count": record_count,
                    "risk_assessment_period_days": tool_data.get(
                        "risk_assessment_period_days"
                    ),
                    "risk_results": tool_data.get("risk_results", []),
                    "warehouse_capacity_summary": tool_data.get(
                        "warehouse_capacity_summary", []
                    ),
                }
                metrics = dict(tool_data.get("metrics") or {})
                metrics.setdefault("record_count", record_count)

                findings = [
                    item
                    if isinstance(item, Finding)
                    else Finding.model_validate(item)
                    for item in tool_data.get("findings", [])
                ]
                recommendations = [
                    item
                    if isinstance(item, Recommendation)
                    else Recommendation.model_validate(item)
                    for item in tool_data.get("recommendations", [])
                ]

                summary = tool_data.get("summary") or (
                    f"{capability_name} completed successfully. "
                    f"Retrieved {record_count} records."
                )

                return self._finalize_output(
                    AgentOutput(
                        request_id=agent_input.request_id,
                        task_id=agent_input.task_id,
                        agent_name=self.name,
                        status="completed",
                        summary=summary,
                        data=structured_data,
                        findings=findings,
                        metrics=metrics,
                        assumptions=list(tool_data.get("assumptions", [])),
                        risks=list(tool_data.get("risks", [])),
                        recommendations=recommendations,
                    ),
                    agent_input=agent_input,
                    start_time=start_time,
                    expected_tool=expected_tool,
                    selected_tool=selected_tool,
                    tool_args=tool_args,
                    token_usage=token_usage,
                )

            if agent_input.task_type == "warehouse_capacity_analysis":
                structured_data = {
                    "record_count": record_count,
                    "as_of_date": tool_data.get("as_of_date"),
                    "snapshot_dates_consistent": tool_data.get(
                        "snapshot_dates_consistent", True
                    ),
                    "warehouse_results": tool_data.get(
                        "warehouse_results", []
                    ),
                }
                metrics = dict(tool_data.get("metrics") or {})
                metrics.setdefault("record_count", record_count)

                findings = [
                    item
                    if isinstance(item, Finding)
                    else Finding.model_validate(item)
                    for item in tool_data.get("findings", [])
                ]
                recommendations = [
                    item
                    if isinstance(item, Recommendation)
                    else Recommendation.model_validate(item)
                    for item in tool_data.get("recommendations", [])
                ]

                summary = tool_data.get("summary") or (
                    f"{capability_name} completed successfully. "
                    f"Retrieved {record_count} records."
                )

                return self._finalize_output(
                    AgentOutput(
                        request_id=agent_input.request_id,
                        task_id=agent_input.task_id,
                        agent_name=self.name,
                        status="completed",
                        summary=summary,
                        data=structured_data,
                        findings=findings,
                        metrics=metrics,
                        assumptions=list(tool_data.get("assumptions", [])),
                        risks=list(tool_data.get("risks", [])),
                        recommendations=recommendations,
                    ),
                    agent_input=agent_input,
                    start_time=start_time,
                    expected_tool=expected_tool,
                    selected_tool=selected_tool,
                    tool_args=tool_args,
                    token_usage=token_usage,
                )

            if agent_input.task_type == "replenishment_requirement_analysis":
                structured_data = {
                    "record_count": record_count,
                    "as_of_date": tool_data.get("as_of_date"),
                    "analysis_period_days": tool_data.get(
                        "analysis_period_days"
                    ),
                    "snapshot_dates_consistent": tool_data.get(
                        "snapshot_dates_consistent", True
                    ),
                    "replenishment_results": tool_data.get(
                        "replenishment_results", []
                    ),
                    "warehouse_replenishment_summary": tool_data.get(
                        "warehouse_replenishment_summary", []
                    ),
                }
                metrics = dict(tool_data.get("metrics") or {})
                metrics.setdefault("record_count", record_count)

                findings = [
                    item
                    if isinstance(item, Finding)
                    else Finding.model_validate(item)
                    for item in tool_data.get("findings", [])
                ]
                recommendations = [
                    item
                    if isinstance(item, Recommendation)
                    else Recommendation.model_validate(item)
                    for item in tool_data.get("recommendations", [])
                ]

                summary = tool_data.get("summary") or (
                    f"{capability_name} completed successfully. "
                    f"Retrieved {record_count} records."
                )

                return self._finalize_output(
                    AgentOutput(
                        request_id=agent_input.request_id,
                        task_id=agent_input.task_id,
                        agent_name=self.name,
                        status="completed",
                        summary=summary,
                        data=structured_data,
                        findings=findings,
                        metrics=metrics,
                        assumptions=list(tool_data.get("assumptions", [])),
                        risks=list(tool_data.get("risks", [])),
                        recommendations=recommendations,
                    ),
                    agent_input=agent_input,
                    start_time=start_time,
                    expected_tool=expected_tool,
                    selected_tool=selected_tool,
                    tool_args=tool_args,
                    token_usage=token_usage,
                )

            # Return standardized AgentOutput
            return self._finalize_output(
                AgentOutput(
                    request_id=agent_input.request_id,
                    task_id=agent_input.task_id,
                    agent_name=self.name,
                    status="completed",
                    summary=(
                        f"{capability_name} completed successfully. "
                        f"Retrieved {record_count} records."
                    ),
                    data=tool_data,
                    metrics={
                        "record_count": record_count
                    }
                ),
                agent_input=agent_input,
                start_time=start_time,
                expected_tool=expected_tool,
                selected_tool=selected_tool,
                tool_args=tool_args,
                token_usage=token_usage,
            )

        except Exception as exc:
            error_code, summary, message = self._classify_exception(exc)
            return self._finalize_output(
                AgentOutput(
                    request_id=agent_input.request_id,
                    task_id=agent_input.task_id,
                    agent_name=self.name,
                    status="failed",
                    summary=summary,
                    errors=[
                        AgentError(
                            code=error_code,
                            message=message,
                        )
                    ]
                ),
                agent_input=agent_input,
                start_time=start_time,
                expected_tool=expected_tool,
                selected_tool=selected_tool,
                tool_args=tool_args,
                token_usage=token_usage,
            )
