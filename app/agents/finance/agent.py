import json
import os
from typing import Any, Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from app.agents.base_agent import BaseAgent
from app.agents.finance.analytics import (
    compare_financial_periods,
    compute_financial_metrics,
    resolve_date_range,
    simulate_financial_scenario,
)
from app.agents.finance.prompts import (
    FINANCE_JSON_FORMAT_INSTRUCTIONS,
    FINANCE_SYSTEM_PROMPT,
)
from app.agents.finance.tools import (
    FINANCE_TOOL_SCHEMAS,
    build_finance_tool_executor,
)
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import (
    AgentError,
    AgentOutput,
    Finding,
    Recommendation,
)
from app.data.sources.finance_loader import (
    fetch_inventory_valuation_snapshot,
    fetch_purchase_orders_summary,
    fetch_table_date_coverage,
    load_budgets_dataframe,
    load_finance_dataframe,
)

load_dotenv()

_FILTER_AND_SIM_KEYS = {
    "start_date",
    "end_date",
    "product_id",
    "category",
    "department",
    "allocation_method",
    "finance_csv_path",
    "period_a_start",
    "period_a_end",
    "period_b_start",
    "period_b_end",
    "as_of_date",
    "revenue_change_pct",
    "price_change_pct",
    "volume_change_pct",
    "discount_change_pct",
    "target_discount_rate_pct",
    "discount_rate_delta_pts",
    "cogs_change_pct",
    "shipping_change_pct",
    "packaging_change_pct",
    "marketing_change_pct",
    "operational_change_pct",
    "procurement_change_pct",
    "target_min_margin_pct",
}

_SIMULATION_PARAM_KEYS = (
    "revenue_change_pct",
    "price_change_pct",
    "volume_change_pct",
    "discount_change_pct",
    "target_discount_rate_pct",
    "discount_rate_delta_pts",
    "cogs_change_pct",
    "shipping_change_pct",
    "packaging_change_pct",
    "marketing_change_pct",
    "operational_change_pct",
    "procurement_change_pct",
    "target_min_margin_pct",
)

_INVENTORY_KEYWORDS = (
    "inventory",
    "stock",
    "purchase order",
    "procurement",
    "working capital",
    "supplier",
    "مخزون",
    "مشتريات",
    "رأس المال",
)


class _LLMFinding(BaseModel):
    title: str
    description: str
    evidence: list[str] = Field(default_factory=list)


class _LLMRecommendation(BaseModel):
    action: str
    reason: str
    priority: Literal["low", "medium", "high"] = "medium"


class _FinanceLLMReport(BaseModel):
    summary: str
    findings: list[_LLMFinding]
    recommendations: list[_LLMRecommendation]
    assumptions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)


def _extract_tool_error(raw_result: str) -> Optional[str]:
    """Detect structured {"error": "..."} payloads returned by tools."""
    try:
        parsed = json.loads(raw_result)
    except Exception:
        return None
    if isinstance(parsed, dict) and parsed.get("error"):
        return str(parsed["error"])
    return None


def _has_required_core_data(
    task_type: str,
    execution_metrics: dict[str, Any],
    objective: str = "",
) -> bool:
    """
    Strict task-aware validation: requires the exact metric(s) matching the task_type
    (and objective when task_type is generic) without accepting unrelated P&L substitutes.
    """
    t = (task_type or "").lower()
    obj = (objective or "").lower()

    has_pnl = bool(execution_metrics.get("pnl"))
    budget_obj = execution_metrics.get("budget_analysis")
    has_budget = bool(isinstance(budget_obj, dict) and budget_obj and "error" not in budget_obj)
    has_products = bool(
        execution_metrics.get("top_products") or execution_metrics.get("bottom_products")
    )
    comp_obj = execution_metrics.get("period_comparison")
    has_comp = bool(isinstance(comp_obj, dict) and "comparison" in comp_obj)
    sim_obj = execution_metrics.get("what_if_simulation")
    has_sim = bool(isinstance(sim_obj, dict) and "simulated" in sim_obj)
    inv_obj = execution_metrics.get("inventory_financial_exposure")
    has_inv = bool(isinstance(inv_obj, dict) and inv_obj and "error" not in inv_obj)

    required_checks: list[bool] = []

    if "budget" in t:
        required_checks.append(has_budget)
    if "product" in t or "sku" in t:
        required_checks.append(has_products)
    if "compar" in t:
        required_checks.append(has_comp)
    if "simulat" in t or "what_if" in t or "feasibil" in t:
        required_checks.append(has_sim)
    if "inventory" in t:
        required_checks.append(has_inv)
    if "procurement" in t and "inventory" not in t:
        has_proc_budget = has_budget and any(
            d.strip().lower() == "procurement"
            for d in (budget_obj.get("by_department") or {})
        )
        required_checks.append(has_inv or has_proc_budget)
    if "pnl" in t or "profit_and_loss" in t or "financial_analysis" in t:
        required_checks.append(has_pnl)

    if required_checks:
        return all(required_checks)

    # Generic task_type fallback: inspect explicit objective requirements
    if "budget" in obj and "variance" in obj:
        return has_budget
    if "compare" in obj and ("period" in obj or "mom" in obj or "yoy" in obj):
        return has_comp
    if "simulate" in obj or "what-if" in obj or "what if" in obj:
        return has_sim

    return has_pnl


class FinanceAgent(BaseAgent):
    name = "FinanceAgent"

    def __init__(
        self,
        model_name: Optional[str] = None,
        use_llm: bool = True,
        max_tool_rounds: int = 6,
    ):
        self._explicit_model_name = model_name
        self.model_name = (
            model_name
            or os.getenv("GEMINI_MODEL")
            or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        )
        self.use_llm = use_llm
        self.max_tool_rounds = max_tool_rounds

    def _create_groq_client(self, api_key: str):
        from groq import Groq

        return Groq(api_key=api_key, max_retries=1)

    def _resolve_params(
        self, agent_input: AgentInput
    ) -> tuple[Optional[str], str, str, Optional[str], str]:
        ctx: dict[str, Any] = agent_input.context or {}
        constraints: dict[str, Any] = agent_input.constraints or {}

        csv_path: Optional[str] = ctx.get("finance_csv_path")
        if not csv_path:
            for ref in agent_input.data_references:
                if isinstance(ref, str) and ref.endswith(".csv"):
                    csv_path = ref
                    break

        start_date, end_date, date_assumption = resolve_date_range(
            start_date=ctx.get("start_date") or constraints.get("start_date"),
            end_date=ctx.get("end_date") or constraints.get("end_date"),
            user_request=agent_input.user_request,
            task_description=agent_input.task_description,
        )
        allocation_method = str(
            ctx.get("allocation_method") or constraints.get("allocation_method") or "revenue"
        )
        return csv_path, start_date, end_date, date_assumption, allocation_method

    def run(self, agent_input: AgentInput) -> AgentOutput:
        csv_path, default_start, default_end, date_assumption, allocation_method = (
            self._resolve_params(agent_input)
        )

        if not self.use_llm:
            return self._run_deterministic(
                agent_input,
                csv_path=csv_path,
                start_date=default_start,
                end_date=default_end,
                date_assumption=date_assumption,
                allocation_method=allocation_method,
                execution_mode="deterministic_direct",
            )

        provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        groq_key = os.getenv("GROQ_API_KEY")
        explicit = self._explicit_model_name or ""

        use_gemini = (
            explicit.startswith("gemini")
            or provider == "gemini"
            or (
                not provider
                and bool(gemini_key)
                and not explicit.startswith(("openai/", "qwen/", "llama", "meta-"))
            )
        )

        if use_gemini and gemini_key:
            gemini_model = explicit or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
            try:
                return self._run_with_gemini(
                    agent_input,
                    api_key=gemini_key,
                    model_name=gemini_model,
                    csv_path=csv_path,
                    default_start=default_start,
                    default_end=default_end,
                    date_assumption=date_assumption,
                    allocation_method=allocation_method,
                )
            except Exception as exc:
                fallback_output = self._run_deterministic(
                    agent_input,
                    csv_path=csv_path,
                    start_date=default_start,
                    end_date=default_end,
                    date_assumption=date_assumption,
                    allocation_method=allocation_method,
                    execution_mode="deterministic_fallback",
                )
                fallback_output.status = "partial"
                fallback_output.assumptions.append(
                    f"Executed deterministic analytics fallback due to Gemini LLM error: {type(exc).__name__}."
                )
                fallback_output.errors.append(
                    AgentError(
                        code="LLM_FALLBACK",
                        message=f"Gemini LLM execution failed ({type(exc).__name__}: {str(exc)}); returned deterministic fallback output.",
                    )
                )
                return fallback_output

        if not groq_key:
            fallback_output = self._run_deterministic(
                agent_input,
                csv_path=csv_path,
                start_date=default_start,
                end_date=default_end,
                date_assumption=date_assumption,
                allocation_method=allocation_method,
                execution_mode="deterministic_fallback",
            )
            fallback_output.status = "partial"
            fallback_output.assumptions.append(
                "No LLM API key (GEMINI_API_KEY / GROQ_API_KEY) configured; executed deterministic financial analytics."
            )
            fallback_output.errors.append(
                AgentError(
                    code="MISSING_LLM_API_KEY",
                    message="Neither GEMINI_API_KEY nor GROQ_API_KEY is set; executed deterministic fallback.",
                )
            )
            return fallback_output

        try:
            return self._run_with_groq(
                agent_input,
                api_key=groq_key,
                csv_path=csv_path,
                default_start=default_start,
                default_end=default_end,
                date_assumption=date_assumption,
                allocation_method=allocation_method,
            )
        except Exception as exc:
            fallback_output = self._run_deterministic(
                agent_input,
                csv_path=csv_path,
                start_date=default_start,
                end_date=default_end,
                date_assumption=date_assumption,
                allocation_method=allocation_method,
                execution_mode="deterministic_fallback",
            )
            fallback_output.status = "partial"
            fallback_output.assumptions.append(
                f"Executed deterministic analytics fallback due to Groq LLM error: {type(exc).__name__}."
            )
            fallback_output.errors.append(
                AgentError(
                    code="LLM_FALLBACK",
                    message=f"Groq LLM execution failed ({type(exc).__name__}: {str(exc)}); returned deterministic fallback output.",
                )
            )
            return fallback_output

    def _run_with_gemini(
        self,
        agent_input: AgentInput,
        api_key: str,
        *,
        model_name: str = "gemini-3.5-flash-lite",
        csv_path: Optional[str] = None,
        default_start: str,
        default_end: str,
        date_assumption: Optional[str] = None,
        allocation_method: str = "revenue",
    ) -> AgentOutput:
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
        from langchain_google_genai import ChatGoogleGenerativeAI

        def _extract_text(content: Any) -> str:
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                parts = []
                for block in content:
                    if isinstance(block, str):
                        parts.append(block)
                    elif isinstance(block, dict) and "text" in block:
                        parts.append(str(block["text"]))
                return "\n".join(parts).strip()
            return str(content or "").strip()

        execution_metrics: dict[str, Any] = {"execution_mode": "llm_tool_calling"}
        tool_execution_log: list[dict[str, Any]] = []
        tool_executor = build_finance_tool_executor(
            execution_metrics=execution_metrics,
            csv_path=csv_path,
            default_start_date=default_start,
            default_end_date=default_end,
            default_allocation_method=allocation_method,
        )

        upstream_insights = {
            k: v
            for k, v in (agent_input.context or {}).items()
            if k not in _FILTER_AND_SIM_KEYS
        }

        task_prompt = (
            f"### Orchestrator Task Payload\n"
            f"- **Task Type**: {agent_input.task_type}\n"
            f"- **Task Description**: {agent_input.task_description}\n"
            f"- **User Request**: {agent_input.user_request}\n"
            f"- **Objective**: {agent_input.objective}\n"
            f"- **Effective Reporting Period**: {default_start} to {default_end}\n"
            f"- **Allocation Method**: {allocation_method}\n"
            f"- **Context**: {json.dumps(agent_input.context, default=str)}\n"
            f"- **Constraints**: {json.dumps(agent_input.constraints, default=str)}\n"
            f"- **Data References**: {agent_input.data_references}\n"
        )

        if upstream_insights:
            task_prompt += (
                f"\n### Cross-Department Insights Passed by Orchestrator\n"
                f"Align your financial analysis and recommendations with these upstream agent outputs:\n"
                f"{json.dumps(upstream_insights, default=str)}\n"
            )

        task_prompt += (
            "\nYou MUST call your financial tools first to retrieve verified data and compute exact "
            "metrics before producing your final executive analysis."
        )

        llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.1,
            google_api_key=api_key,
        )
        llm_with_tools = llm.bind_tools(FINANCE_TOOL_SCHEMAS)

        lc_messages: list[Any] = [
            SystemMessage(content=FINANCE_SYSTEM_PROMPT),
            HumanMessage(content=task_prompt),
        ]

        analysis_text = ""
        final_analysis_received = False

        for round_idx in range(self.max_tool_rounds):
            ai_msg = llm_with_tools.invoke(lc_messages)
            lc_messages.append(ai_msg)

            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                analysis_text = _extract_text(ai_msg.content)
                final_analysis_received = bool(analysis_text)
                break

            for idx, tc in enumerate(tool_calls):
                fn_name = tc.get("name", "")
                tc_id = tc.get("id") or f"call_{round_idx}_{idx}"
                fn_args = tc.get("args") or {}
                if isinstance(fn_args, str):
                    fn_args = json.loads(fn_args or "{}")

                tool_fn = tool_executor.get(fn_name)
                if not tool_fn:
                    err_msg = f"Unknown tool: {fn_name}"
                    tool_result = json.dumps({"error": err_msg})
                    tool_execution_log.append(
                        {"tool": fn_name, "status": "error", "error": err_msg}
                    )
                else:
                    try:
                        tool_result = tool_fn(**fn_args)
                        returned_err = _extract_tool_error(tool_result)
                        if returned_err:
                            tool_execution_log.append(
                                {
                                    "tool": fn_name,
                                    "args": fn_args,
                                    "status": "error",
                                    "error": returned_err,
                                }
                            )
                        else:
                            tool_execution_log.append(
                                {"tool": fn_name, "args": fn_args, "status": "ok", "error": None}
                            )
                    except Exception as tool_err:
                        err_msg = f"Tool execution failed: {str(tool_err)}"
                        tool_result = json.dumps({"error": err_msg})
                        tool_execution_log.append(
                            {"tool": fn_name, "status": "error", "error": err_msg}
                        )

                lc_messages.append(
                    ToolMessage(content=tool_result, tool_call_id=tc_id, name=fn_name)
                )

        successful_tools = [t for t in tool_execution_log if t["status"] == "ok"]
        failed_tools = [t for t in tool_execution_log if t["status"] == "error"]

        if not successful_tools:
            fallback_output = self._run_deterministic(
                agent_input,
                csv_path=csv_path,
                start_date=default_start,
                end_date=default_end,
                date_assumption=date_assumption,
                allocation_method=allocation_method,
                execution_mode="deterministic_fallback",
            )
            fallback_output.status = "partial"
            fallback_output.assumptions.append(
                "Switched to deterministic analytics because no LLM tool call completed successfully."
            )
            fallback_output.errors.append(
                AgentError(
                    code="NO_VERIFIED_TOOL_CALL",
                    message="LLM completed without a successful tool call; returned deterministic fallback.",
                )
            )
            for ft in failed_tools:
                fallback_output.errors.append(
                    AgentError(
                        code="TOOL_EXECUTION_FAILED",
                        message=f"{ft['tool']}: {ft['error']}",
                    )
                )
            return fallback_output

        if "structured_data" not in execution_metrics:
            ctx = agent_input.context or {}
            constraints = agent_input.constraints or {}
            product_id = ctx.get("product_id") or constraints.get("product_id")
            category = ctx.get("category") or constraints.get("category")

            df = load_finance_dataframe(
                csv_path=csv_path,
                start_date=default_start,
                end_date=default_end,
                product_id=product_id,
                allocation_method=allocation_method,  # type: ignore[arg-type]
            )
            if category and not df.empty and "category" in df.columns:
                df = df[
                    df["category"].astype(str).str.strip().str.lower()
                    == category.strip().lower()
                ]

            budgets_df = (
                None
                if csv_path
                else load_budgets_dataframe(start_date=default_start, end_date=default_end)
            )
            po_df = None
            table_cov = None
            if not csv_path:
                try:
                    po_df = fetch_purchase_orders_summary(
                        start_date=default_start, end_date=default_end
                    )
                except Exception:
                    po_df = None
                try:
                    table_cov = fetch_table_date_coverage()
                except Exception:
                    table_cov = None

            base_analysis = compute_financial_metrics(
                df,
                budgets_df=budgets_df,
                po_df=po_df,
                table_coverage=table_cov,
                query_start_date=default_start,
                query_end_date=default_end,
            )
            execution_metrics.setdefault("pnl", base_analysis["pnl"])
            execution_metrics.setdefault("budget_analysis", base_analysis["budget_analysis"])
            execution_metrics.setdefault("cost_coverage", base_analysis["cost_coverage"])
            execution_metrics.setdefault("data_coverage", base_analysis["data_coverage"])
            execution_metrics.setdefault("data_quality", base_analysis["data_quality"])
            execution_metrics.setdefault("expense_trends", base_analysis["expense_trends"])
            execution_metrics.setdefault(
                "next_month_projection", base_analysis["next_month_projection"]
            )
            execution_metrics.setdefault("anomalies", base_analysis["anomalies"])
            execution_metrics["structured_data"] = base_analysis["structured_data"]

        structured_data = execution_metrics.pop("structured_data", {})
        execution_metrics["tool_execution_summary"] = {
            "total_calls": len(tool_execution_log),
            "succeeded": len(successful_tools),
            "failed": len(failed_tools),
            "final_analysis_received": final_analysis_received,
            "tools_used": [t["tool"] for t in successful_tools],
        }

        errors: list[AgentError] = []
        extra_risks: list[str] = []

        if not final_analysis_received:
            errors.append(
                AgentError(
                    code="MAX_TOOL_ROUNDS_EXCEEDED",
                    message=(
                        f"Reached max_tool_rounds ({self.max_tool_rounds}) without receiving a "
                        "final LLM analysis message."
                    ),
                )
            )
            extra_risks.append(
                f"Tool calling loop exhausted {self.max_tool_rounds} rounds before final narrative synthesis."
            )

        analysis_section = (
            analysis_text
            if final_analysis_received
            else "Tool loop hit max_tool_rounds before narrative synthesis. Summarize strictly from Exact Tool Metrics below."
        )
        structured_llm = llm.with_structured_output(_FinanceLLMReport)
        structuring_prompt = (
            "You are a strict financial report formatter. Populate every field of the schema "
            "accurately using ONLY the verified numbers and product IDs below.\n\n"
            f"{FINANCE_JSON_FORMAT_INSTRUCTIONS}\n\n"
            f"### Verified Analysis Summary\n{analysis_section}\n\n"
            f"### Exact Tool Metrics\n{json.dumps(execution_metrics, default=str)}"
        )
        report = structured_llm.invoke(structuring_prompt)

        default_accounting_assumptions = [
            f"Shared daily expenses and ad spend use {allocation_method}-based allocation across products; product-linked expenses are assigned directly.",
            "Net Revenue = Gross Revenue - Discounts - Refunds (pre-tax; tax excluded from revenue).",
        ]
        assumptions = list(
            dict.fromkeys(
                (report.assumptions or default_accounting_assumptions)
                + ([date_assumption] if date_assumption else [])
            )
        )
        merged_risks = list(
            dict.fromkeys(report.risks + execution_metrics.get("anomalies", []) + extra_risks)
        )

        for ft in failed_tools:
            errors.append(
                AgentError(
                    code="TOOL_EXECUTION_FAILED",
                    message=f"{ft['tool']}: {ft['error']}",
                )
            )
            merged_risks = list(
                dict.fromkeys(merged_risks + [f"Tool '{ft['tool']}' failed: {ft['error']}"])
            )

        if not _has_required_core_data(
            agent_input.task_type, execution_metrics, objective=agent_input.objective
        ):
            errors.append(
                AgentError(
                    code="NO_FINANCIAL_DATA",
                    message=(
                        f"Required financial metrics for task_type '{agent_input.task_type}' "
                        "were not returned for the requested filters."
                    ),
                )
            )

        status = "partial" if errors else "completed"

        return AgentOutput(
            request_id=agent_input.request_id,
            task_id=agent_input.task_id,
            agent_name=agent_input.agent_name or self.name,
            status=status,
            summary=report.summary,
            data=structured_data,
            findings=[
                Finding(title=f.title, description=f.description, evidence=f.evidence)
                for f in report.findings
            ],
            metrics=execution_metrics,
            assumptions=assumptions,
            risks=merged_risks,
            recommendations=[
                Recommendation(action=r.action, reason=r.reason, priority=r.priority)
                for r in report.recommendations
            ],
            errors=errors,
        )

    def _run_with_groq(
        self,
        agent_input: AgentInput,
        api_key: str,
        *,
        csv_path: Optional[str] = None,
        default_start: str,
        default_end: str,
        date_assumption: Optional[str] = None,
        allocation_method: str = "revenue",
    ) -> AgentOutput:
        client = self._create_groq_client(api_key)
        execution_metrics: dict[str, Any] = {"execution_mode": "llm_tool_calling"}
        tool_execution_log: list[dict[str, Any]] = []
        tool_executor = build_finance_tool_executor(
            execution_metrics=execution_metrics,
            csv_path=csv_path,
            default_start_date=default_start,
            default_end_date=default_end,
            default_allocation_method=allocation_method,
        )

        upstream_insights = {
            k: v
            for k, v in (agent_input.context or {}).items()
            if k not in _FILTER_AND_SIM_KEYS
        }

        task_prompt = (
            f"### Orchestrator Task Payload\n"
            f"- **Task Type**: {agent_input.task_type}\n"
            f"- **Task Description**: {agent_input.task_description}\n"
            f"- **User Request**: {agent_input.user_request}\n"
            f"- **Objective**: {agent_input.objective}\n"
            f"- **Effective Reporting Period**: {default_start} to {default_end}\n"
            f"- **Allocation Method**: {allocation_method}\n"
            f"- **Context**: {json.dumps(agent_input.context, default=str)}\n"
            f"- **Constraints**: {json.dumps(agent_input.constraints, default=str)}\n"
            f"- **Data References**: {agent_input.data_references}\n"
        )

        if upstream_insights:
            task_prompt += (
                f"\n### Cross-Department Insights Passed by Orchestrator\n"
                f"Align your financial analysis and recommendations with these upstream agent outputs:\n"
                f"{json.dumps(upstream_insights, default=str)}\n"
            )

        task_prompt += (
            "\nYou MUST call your financial tools first to retrieve verified data and compute exact "
            "metrics before producing your final executive analysis."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": FINANCE_SYSTEM_PROMPT},
            {"role": "user", "content": task_prompt},
        ]

        # Step 1: Multi-round Tool Calling loop with explicit final-analysis tracking
        analysis_text = ""
        final_analysis_received = False

        for round_idx in range(self.max_tool_rounds):
            desired_choice = "required" if round_idx == 0 else "auto"
            try:
                response = client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    tools=FINANCE_TOOL_SCHEMAS,
                    tool_choice=desired_choice,
                    temperature=0.1,
                    max_tokens=2048,
                )
            except Exception as exc:
                if desired_choice == "required" and getattr(exc, "status_code", None) == 400:
                    response = client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        tools=FINANCE_TOOL_SCHEMAS,
                        tool_choice="auto",
                        temperature=0.1,
                        max_tokens=2048,
                    )
                else:
                    raise

            assistant_msg = response.choices[0].message

            if not assistant_msg.tool_calls:
                analysis_text = (assistant_msg.content or "").strip()
                final_analysis_received = bool(analysis_text)
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in assistant_msg.tool_calls
                    ],
                }
            )

            for tc in assistant_msg.tool_calls:
                fn_name = tc.function.name
                tool_fn = tool_executor.get(fn_name)
                if not tool_fn:
                    err_msg = f"Unknown tool: {fn_name}"
                    tool_result = json.dumps({"error": err_msg})
                    tool_execution_log.append(
                        {"tool": fn_name, "status": "error", "error": err_msg}
                    )
                else:
                    try:
                        fn_args = json.loads(tc.function.arguments or "{}")
                        tool_result = tool_fn(**fn_args)
                        returned_err = _extract_tool_error(tool_result)
                        if returned_err:
                            tool_execution_log.append(
                                {
                                    "tool": fn_name,
                                    "args": fn_args,
                                    "status": "error",
                                    "error": returned_err,
                                }
                            )
                        else:
                            tool_execution_log.append(
                                {"tool": fn_name, "args": fn_args, "status": "ok", "error": None}
                            )
                    except Exception as tool_err:
                        err_msg = f"Tool execution failed: {str(tool_err)}"
                        tool_result = json.dumps({"error": err_msg})
                        tool_execution_log.append(
                            {"tool": fn_name, "status": "error", "error": err_msg}
                        )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_result,
                    }
                )

        successful_tools = [t for t in tool_execution_log if t["status"] == "ok"]
        failed_tools = [t for t in tool_execution_log if t["status"] == "error"]

        # Guard against zero verified tool executions (prevents ungrounded LLM hallucination)
        if not successful_tools:
            fallback_output = self._run_deterministic(
                agent_input,
                csv_path=csv_path,
                start_date=default_start,
                end_date=default_end,
                date_assumption=date_assumption,
                allocation_method=allocation_method,
                execution_mode="deterministic_fallback",
            )
            fallback_output.status = "partial"
            fallback_output.assumptions.append(
                "Switched to deterministic analytics because no LLM tool call completed successfully."
            )
            fallback_output.errors.append(
                AgentError(
                    code="NO_VERIFIED_TOOL_CALL",
                    message="LLM completed without a successful tool call; returned deterministic fallback.",
                )
            )
            for ft in failed_tools:
                fallback_output.errors.append(
                    AgentError(
                        code="TOOL_EXECUTION_FAILED",
                        message=f"{ft['tool']}: {ft['error']}",
                    )
                )
            return fallback_output

        # Guarantee structured_data for downstream ML Prediction & OR Optimization
        if "structured_data" not in execution_metrics:
            ctx = agent_input.context or {}
            constraints = agent_input.constraints or {}
            product_id = ctx.get("product_id") or constraints.get("product_id")
            category = ctx.get("category") or constraints.get("category")

            df = load_finance_dataframe(
                csv_path=csv_path,
                start_date=default_start,
                end_date=default_end,
                product_id=product_id,
                allocation_method=allocation_method,  # type: ignore[arg-type]
            )
            if category and not df.empty and "category" in df.columns:
                df = df[
                    df["category"].astype(str).str.strip().str.lower()
                    == category.strip().lower()
                ]

            budgets_df = (
                None
                if csv_path
                else load_budgets_dataframe(start_date=default_start, end_date=default_end)
            )
            po_df = None
            table_cov = None
            if not csv_path:
                try:
                    po_df = fetch_purchase_orders_summary(
                        start_date=default_start, end_date=default_end
                    )
                except Exception:
                    po_df = None
                try:
                    table_cov = fetch_table_date_coverage()
                except Exception:
                    table_cov = None

            base_analysis = compute_financial_metrics(
                df,
                budgets_df=budgets_df,
                po_df=po_df,
                table_coverage=table_cov,
                query_start_date=default_start,
                query_end_date=default_end,
            )
            execution_metrics.setdefault("pnl", base_analysis["pnl"])
            execution_metrics.setdefault("budget_analysis", base_analysis["budget_analysis"])
            execution_metrics.setdefault("cost_coverage", base_analysis["cost_coverage"])
            execution_metrics.setdefault("data_coverage", base_analysis["data_coverage"])
            execution_metrics.setdefault("data_quality", base_analysis["data_quality"])
            execution_metrics.setdefault("expense_trends", base_analysis["expense_trends"])
            execution_metrics.setdefault(
                "next_month_projection", base_analysis["next_month_projection"]
            )
            execution_metrics.setdefault("anomalies", base_analysis["anomalies"])
            execution_metrics["structured_data"] = base_analysis["structured_data"]

        structured_data = execution_metrics.pop("structured_data", {})
        execution_metrics["tool_execution_summary"] = {
            "total_calls": len(tool_execution_log),
            "succeeded": len(successful_tools),
            "failed": len(failed_tools),
            "final_analysis_received": final_analysis_received,
            "tools_used": [t["tool"] for t in successful_tools],
        }

        errors: list[AgentError] = []
        extra_risks: list[str] = []

        if not final_analysis_received:
            errors.append(
                AgentError(
                    code="MAX_TOOL_ROUNDS_EXCEEDED",
                    message=(
                        f"Reached max_tool_rounds ({self.max_tool_rounds}) without receiving a "
                        "final LLM analysis message."
                    ),
                )
            )
            extra_risks.append(
                f"Tool calling loop exhausted {self.max_tool_rounds} rounds before final narrative synthesis."
            )

        # Step 2: Structured JSON formatting pass via Groq JSON mode (with cross-model fallback)
        analysis_section = (
            analysis_text
            if final_analysis_received
            else "Tool loop hit max_tool_rounds before narrative synthesis. Summarize strictly from Exact Tool Metrics below."
        )
        structuring_messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict financial JSON formatter. Output ONLY valid JSON adhering "
                    "to the requested schema and preserve all exact numbers and product IDs."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{FINANCE_JSON_FORMAT_INSTRUCTIONS}\n\n"
                    f"### Verified Analysis Summary\n{analysis_section}\n\n"
                    f"### Exact Tool Metrics\n{json.dumps(execution_metrics, default=str)}"
                ),
            },
        ]

        try:
            structured_response = client.chat.completions.create(
                model=self.model_name,
                messages=structuring_messages,
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=2500,
            )
        except Exception as json_exc:
            if getattr(json_exc, "status_code", None) == 400:
                structured_response = client.chat.completions.create(
                    model=self.model_name,
                    messages=structuring_messages,
                    temperature=0.0,
                    max_tokens=2500,
                )
            else:
                raise

        raw_json = (structured_response.choices[0].message.content or "{}").strip()
        if "<think>" in raw_json and "</think>" in raw_json:
            raw_json = raw_json.split("</think>", 1)[1].strip()
        if raw_json.startswith("```"):
            lines = raw_json.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw_json = "\n".join(lines).strip()

        report = _FinanceLLMReport.model_validate_json(raw_json)

        default_accounting_assumptions = [
            f"Shared daily expenses and ad spend use {allocation_method}-based allocation across products; product-linked expenses are assigned directly.",
            "Net Revenue = Gross Revenue - Discounts - Refunds (pre-tax; tax excluded from revenue).",
        ]
        assumptions = list(
            dict.fromkeys(
                (report.assumptions or default_accounting_assumptions)
                + ([date_assumption] if date_assumption else [])
            )
        )
        merged_risks = list(
            dict.fromkeys(report.risks + execution_metrics.get("anomalies", []) + extra_risks)
        )

        for ft in failed_tools:
            errors.append(
                AgentError(
                    code="TOOL_EXECUTION_FAILED",
                    message=f"{ft['tool']}: {ft['error']}",
                )
            )
            merged_risks = list(
                dict.fromkeys(merged_risks + [f"Tool '{ft['tool']}' failed: {ft['error']}"])
            )

        if not _has_required_core_data(
            agent_input.task_type, execution_metrics, objective=agent_input.objective
        ):
            errors.append(
                AgentError(
                    code="NO_FINANCIAL_DATA",
                    message=(
                        f"Required financial metrics for task_type '{agent_input.task_type}' "
                        "were not returned for the requested filters."
                    ),
                )
            )

        status = "partial" if errors else "completed"

        return AgentOutput(
            request_id=agent_input.request_id,
            task_id=agent_input.task_id,
            agent_name=agent_input.agent_name or self.name,
            status=status,
            summary=report.summary,
            data=structured_data,
            findings=[
                Finding(title=f.title, description=f.description, evidence=f.evidence)
                for f in report.findings
            ],
            metrics=execution_metrics,
            assumptions=assumptions,
            risks=merged_risks,
            recommendations=[
                Recommendation(action=r.action, reason=r.reason, priority=r.priority)
                for r in report.recommendations
            ],
            errors=errors,
        )

    def _run_deterministic(
        self,
        agent_input: AgentInput,
        *,
        csv_path: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        date_assumption: Optional[str] = None,
        allocation_method: str = "revenue",
        execution_mode: str = "deterministic",
    ) -> AgentOutput:
        ctx: dict[str, Any] = agent_input.context or {}
        constraints: dict[str, Any] = agent_input.constraints or {}

        eff_start, eff_end, extra_date_note = resolve_date_range(
            start_date=start_date or ctx.get("start_date") or constraints.get("start_date"),
            end_date=end_date or ctx.get("end_date") or constraints.get("end_date"),
            user_request=agent_input.user_request,
            task_description=agent_input.task_description,
        )
        final_date_note = date_assumption or extra_date_note

        product_id: Optional[str] = ctx.get("product_id") or constraints.get("product_id")
        category: Optional[str] = ctx.get("category") or constraints.get("category")
        department: Optional[str] = ctx.get("department") or constraints.get("department")

        def _load_df(s_date: Optional[str], e_date: Optional[str]):
            loaded = load_finance_dataframe(
                csv_path=csv_path,
                start_date=s_date,
                end_date=e_date,
                product_id=product_id,
                allocation_method=allocation_method,  # type: ignore[arg-type]
            )
            if category and not loaded.empty and "category" in loaded.columns:
                loaded = loaded[
                    loaded["category"].astype(str).str.strip().str.lower()
                    == category.strip().lower()
                ]
            return loaded

        df = _load_df(eff_start, eff_end)
        budgets_df = (
            None
            if csv_path is not None
            else load_budgets_dataframe(
                start_date=eff_start, end_date=eff_end, department=department
            )
        )
        po_df = None
        table_cov = None
        if csv_path is None:
            try:
                po_df = fetch_purchase_orders_summary(
                    start_date=eff_start, end_date=eff_end, product_id=product_id
                )
            except Exception:
                po_df = None
            try:
                table_cov = fetch_table_date_coverage()
            except Exception:
                table_cov = None

        analysis = compute_financial_metrics(
            df,
            budgets_df=budgets_df,
            po_df=po_df,
            department_filter=department if csv_path is not None else None,
            table_coverage=table_cov,
            query_start_date=eff_start,
            query_end_date=eff_end,
        )
        pnl = analysis["pnl"]
        budget_info = analysis["budget_analysis"]
        products = analysis["product_profitability"]
        anomalies = list(analysis["anomalies"])
        cost_coverage = analysis["cost_coverage"]
        data_coverage = analysis["data_coverage"]
        data_quality = analysis["data_quality"]
        expense_trends = analysis["expense_trends"]
        next_month_proj = analysis["next_month_projection"]
        structured_data = analysis["structured_data"]

        assumptions = [
            "Net Revenue = Gross Revenue - Discounts - Refunds (pre-tax; tax excluded from revenue).",
            f"Shared daily operational overhead and ad spend use {allocation_method}-based allocation; product-linked expenses are assigned directly and zero-sales expense days are preserved.",
        ]
        if final_date_note:
            assumptions.append(final_date_note)
        if budget_info.get("proration_applied"):
            assumptions.append(
                "Departmental budgets were temporally prorated to match the queried date window."
            )
        if budget_info.get("procurement_spend_basis") == "purchase_orders_received":
            assumptions.append(
                "Procurement budget actual spend is measured from received supplier Purchase Orders (po_received_cost_egp)."
            )

        if not pnl:
            return AgentOutput(
                request_id=agent_input.request_id,
                task_id=agent_input.task_id,
                agent_name=agent_input.agent_name or self.name,
                status="partial",
                summary="No financial records matched the requested date range or product filter.",
                data=structured_data,
                metrics={"execution_mode": execution_mode},
                findings=[],
                assumptions=assumptions,
                risks=anomalies,
                recommendations=[
                    Recommendation(
                        action="Adjust query date range or product_id filter.",
                        reason="No matching financial records were found in the database.",
                        priority="medium",
                    )
                ],
                errors=[
                    AgentError(
                        code="NO_FINANCIAL_DATA",
                        message="No records returned for the specified filter parameters.",
                    )
                ],
            )

        errors: list[AgentError] = []
        metrics_payload: dict[str, Any] = {
            "execution_mode": execution_mode,
            "pnl": pnl,
            "budget_analysis": budget_info,
            "cost_coverage": cost_coverage,
            "data_coverage": data_coverage,
            "data_quality": data_quality,
            "top_products": products[:5],
            "bottom_products": products[-5:],
            "monthly_trends": analysis["monthly_trends"],
            "expense_trends": expense_trends,
            "next_month_projection": next_month_proj,
        }

        top_product = products[0] if products else None
        bottom_product = products[-1] if products else None

        findings: list[Finding] = [
            Finding(
                title="Revenue & Profitability Overview",
                description=(
                    f"Realized net revenue reached {pnl['total_revenue']:,.2f} EGP with a gross margin of "
                    f"{pnl['gross_margin_pct']}% and net profit margin of {pnl['net_margin_pct']}%."
                ),
                evidence=[
                    f"Gross Revenue: {pnl['gross_revenue']:,.2f} EGP",
                    f"Discounts: {pnl['total_discounts']:,.2f} EGP ({pnl['discount_rate_pct']}%)",
                    f"Refunds: {pnl['total_refunds']:,.2f} EGP",
                    f"Net Profit: {pnl['net_profit']:,.2f} EGP",
                    f"COGS Coverage: {cost_coverage.get('coverage_pct', 100.0)}% "
                    f"(verified={cost_coverage.get('profitability_verified', True)})",
                ],
            ),
            Finding(
                title="Cost Structure & Expense Trend",
                description=(
                    f"Total operating and direct expenses reached {pnl['total_expenses']:,.2f} EGP "
                    f"with a {expense_trends.get('trend_direction', 'stable')} monthly trend "
                    f"(avg MoM {expense_trends.get('avg_mom_expense_change_pct', 0.0)}%)."
                ),
                evidence=[
                    f"COGS: {pnl['total_cogs']:,.2f} EGP",
                    f"Shipping & Packaging: {pnl['total_shipping_cost'] + pnl['total_packaging_cost']:,.2f} EGP",
                    f"Operations & Overhead: {pnl['total_operational_cost'] + pnl['total_other_operating_cost']:,.2f} EGP",
                    f"Marketing Ad Spend: {pnl['total_marketing_cost']:,.2f} EGP",
                ],
            ),
        ]

        if top_product:
            label = top_product.get("product_name", top_product["product_id"])
            findings.append(
                Finding(
                    title="Top Profit Contributor",
                    description=(
                        f"{label} ({top_product['product_id']}) generated the highest net profit "
                        f"at {top_product['net_profit']:,.2f} EGP ({top_product['net_margin_pct']}% margin)."
                    ),
                    evidence=[
                        f"Revenue: {top_product['revenue']:,.2f} EGP",
                        f"Units Sold: {top_product['units_sold']}",
                        f"COGS Verified: {top_product.get('profitability_verified', True)}",
                    ],
                )
            )

        if budget_info and "by_department" in budget_info and budget_info["by_department"]:
            dept_evidence = []
            for dept_name, info in budget_info["by_department"].items():
                if info["status"] in ("unavailable", "overlap_unverified"):
                    dept_evidence.append(
                        f"{dept_name}: allocated {info['allocated']:,.2f} EGP ({info['status']})"
                    )
                else:
                    dept_evidence.append(
                        f"{dept_name}: {info['actual']:,.2f} / {info['allocated']:,.2f} EGP ({info['utilization_pct']}%)"
                    )
            util_str = (
                f"{budget_info['overall_utilization_pct']}%"
                if budget_info.get("overall_utilization_pct") is not None
                else "unverified (overlapping periods)"
            )
            findings.append(
                Finding(
                    title="Departmental Budget Utilization",
                    description=(
                        f"Tracked budget utilization stands at {util_str} across "
                        f"{len(budget_info['by_department'])} department(s)."
                    ),
                    evidence=dept_evidence,
                )
            )

        # Deterministic Period Comparison
        p_a_start = ctx.get("period_a_start") or constraints.get("period_a_start")
        p_a_end = ctx.get("period_a_end") or constraints.get("period_a_end")
        p_b_start = ctx.get("period_b_start") or constraints.get("period_b_start")
        p_b_end = ctx.get("period_b_end") or constraints.get("period_b_end")
        if p_a_start and p_a_end and p_b_start and p_b_end:
            comp = compare_financial_periods(
                _load_df(p_a_start, p_a_end), _load_df(p_b_start, p_b_end)
            )
            metrics_payload["period_comparison"] = comp
            if "comparison" in comp:
                rev_cmp = comp["comparison"]["total_revenue"]
                prof_cmp = comp["comparison"]["net_profit"]
                findings.append(
                    Finding(
                        title="Period-over-Period Comparison",
                        description=(
                            f"Revenue changed by {rev_cmp['pct_change']}% ({rev_cmp['diff']:,.2f} EGP) "
                            f"and net profit changed by {prof_cmp['pct_change']}% ({prof_cmp['diff']:,.2f} EGP)."
                        ),
                        evidence=[
                            f"Period A ({p_a_start} to {p_a_end}): Net Profit {prof_cmp['period_a']:,.2f} EGP",
                            f"Period B ({p_b_start} to {p_b_end}): Net Profit {prof_cmp['period_b']:,.2f} EGP",
                        ],
                    )
                )
            elif comp.get("error"):
                errors.append(AgentError(code="COMPARISON_FAILED", message=str(comp["error"])))

        # Deterministic What-If Simulation
        sim_kwargs: dict[str, Any] = {}
        for key in _SIMULATION_PARAM_KEYS:
            val = ctx.get(key) if key in ctx else constraints.get(key)
            if val is not None:
                sim_kwargs[key] = float(val)
        if sim_kwargs:
            sim = simulate_financial_scenario(
                df=df,
                budgets_df=budgets_df,
                po_df=po_df,
                query_start_date=eff_start,
                query_end_date=eff_end,
                **sim_kwargs,
            )
            metrics_payload["what_if_simulation"] = sim
            if "simulated" in sim:
                feas = sim["feasibility"]
                findings.append(
                    Finding(
                        title="What-If Financial Simulation & Feasibility",
                        description=(
                            f"Simulated net profit is {sim['simulated']['net_profit']:,.2f} EGP "
                            f"(impact: {sim['net_profit_impact']:+,.2f} EGP / "
                            f"{sim['net_profit_impact_pct']:+.2f}%); overall feasibility: "
                            f"{feas['overall_status']} (profitable={feas['profitable']}, "
                            f"margin_healthy={feas['margin_healthy']}, budget={feas['budget_feasible']})."
                        ),
                        evidence=[
                            f"Simulated Revenue: {sim['simulated']['total_revenue']:,.2f} EGP",
                            f"Simulated Expenses: {sim['simulated']['total_expenses']:,.2f} EGP",
                            f"Simulated Margin: {sim['simulated']['net_margin_pct']}%",
                        ],
                    )
                )
            elif sim.get("error"):
                errors.append(AgentError(code="SIMULATION_FAILED", message=str(sim["error"])))

        # Deterministic Inventory Financial Exposure
        req_text = (
            f"{agent_input.task_type} {agent_input.task_description} {agent_input.user_request}"
        ).lower()
        proc_info = budget_info.get("by_department", {}).get("Procurement", {})
        procurement_overrun = proc_info.get("status") == "over_budget"
        needs_inventory_exposure = csv_path is None and (
            procurement_overrun or any(kw in req_text for kw in _INVENTORY_KEYWORDS)
        )
        if needs_inventory_exposure:
            try:
                as_of = ctx.get("as_of_date") or constraints.get("as_of_date") or eff_end
                inv_df = fetch_inventory_valuation_snapshot(
                    as_of_date=as_of, product_id=product_id
                )
                exp_po_df = (
                    po_df
                    if po_df is not None
                    else fetch_purchase_orders_summary(
                        start_date=eff_start, end_date=eff_end, product_id=product_id
                    )
                )
                tied_up = (
                    round(float(inv_df["inventory_capital_egp"].sum()), 2)
                    if not inv_df.empty
                    else 0.0
                )
                po_ordered = (
                    round(float(exp_po_df["po_ordered_cost_egp"].sum()), 2)
                    if not exp_po_df.empty
                    else 0.0
                )
                po_received = (
                    round(float(exp_po_df["po_received_cost_egp"].sum()), 2)
                    if not exp_po_df.empty
                    else 0.0
                )
                exposure = {
                    "as_of_date": as_of,
                    "tied_up_inventory_capital_egp": tied_up,
                    "unique_purchase_orders": int(exp_po_df["purchase_order_id"].nunique())
                    if not exp_po_df.empty
                    else 0,
                    "purchase_orders_ordered_egp": po_ordered,
                    "purchase_orders_received_egp": po_received,
                }
                metrics_payload["inventory_financial_exposure"] = exposure
                findings.append(
                    Finding(
                        title="Inventory & Procurement Capital Exposure",
                        description=(
                            f"Tied-up inventory capital stands at {tied_up:,.2f} EGP with "
                            f"{po_ordered:,.2f} EGP in purchase orders ({po_received:,.2f} EGP received)."
                        ),
                        evidence=[
                            f"As-Of Date: {as_of}",
                            f"Unique Purchase Orders: {exposure['unique_purchase_orders']}",
                        ],
                    )
                )
            except Exception as inv_exc:
                errors.append(
                    AgentError(
                        code="INVENTORY_EXPOSURE_FAILED",
                        message=f"Could not fetch inventory financial exposure: {type(inv_exc).__name__}",
                    )
                )

        recommendations: list[Recommendation] = []
        if not cost_coverage.get("profitability_verified", True):
            recommendations.append(
                Recommendation(
                    action="Backfill missing unit cost records in finance.product_cost_history.",
                    reason=(
                        f"{len(cost_coverage['missing_cost_products'])} product(s) "
                        f"({cost_coverage['missing_cost_units']} units) lack COGS, overstating reported profit."
                    ),
                    priority="high",
                )
            )

        if budget_info.get("overlapping_budget_periods"):
            recommendations.append(
                Recommendation(
                    action="Deduplicate overlapping budget windows in finance.budgets.",
                    reason=(
                        "Overlapping periods detected in "
                        f"{', '.join(budget_info['overlapping_budget_periods'])}, preventing verified budget checks."
                    ),
                    priority="high",
                )
            )

        if bottom_product and bottom_product["net_margin_pct"] < 15.0:
            b_label = bottom_product.get("product_name", bottom_product["product_id"])
            recommendations.append(
                Recommendation(
                    action=f"Audit pricing and unit cost for {b_label} ({bottom_product['product_id']}).",
                    reason=f"Net profit margin is low at {bottom_product['net_margin_pct']}%.",
                    priority="high",
                )
            )

        if pnl["discount_rate_pct"] > 10.0:
            recommendations.append(
                Recommendation(
                    action="Enforce tighter promotional discount guardrails.",
                    reason=f"Discount rate reached {pnl['discount_rate_pct']}% of gross revenue, compressing margins.",
                    priority="medium",
                )
            )

        for dept_name, info in budget_info.get("by_department", {}).items():
            if info.get("status") == "over_budget" and info.get("variance") is not None:
                recommendations.append(
                    Recommendation(
                        action=f"Review and reallocate {dept_name} department spending.",
                        reason=f"{dept_name} exceeded its allocated budget by {abs(info['variance']):,.2f} EGP.",
                        priority="high",
                    )
                )

        if not recommendations:
            recommendations.append(
                Recommendation(
                    action="Scale inventory and ad allocation for top-margin SKUs.",
                    reason="All tracked departments are within budget and margins remain healthy.",
                    priority="low",
                )
            )

        summary = (
            f"Financial analysis ({analysis['period']['start_date']} to {analysis['period']['end_date']}): "
            f"Net Revenue = {pnl['total_revenue']:,.2f} EGP, Net Profit = {pnl['net_profit']:,.2f} EGP "
            f"({pnl['net_margin_pct']}% net margin)."
        )

        return AgentOutput(
            request_id=agent_input.request_id,
            task_id=agent_input.task_id,
            agent_name=agent_input.agent_name or self.name,
            status="partial" if errors else "completed",
            summary=summary,
            data=structured_data,
            findings=findings,
            metrics=metrics_payload,
            assumptions=assumptions,
            risks=anomalies,
            recommendations=recommendations,
            errors=errors,
        )