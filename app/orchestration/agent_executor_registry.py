import os
import re
from functools import lru_cache

from dotenv import load_dotenv

from app.orchestration.input_builder import extract_date_bounds

_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")

_SALES_ROUTING_QUERIES = {
    "sales_performance_analysis": "sales performance",
    "revenue_trend_analysis": "daily revenue trend",
    "product_performance_analysis": "product category performance",
    "best_selling_low_selling_product_identification": "top best lowest ranked products",
    "customer_purchase_analysis": "customer segment purchases",
    "sales_trend_seasonality_analysis": "sales seasonality by day of week",
}


def _build_sales_routing_query(agent_input) -> str | None:
    """Map SalesAgent task_type to a keyword-safe routing query for SalesAgent."""
    task_type = (getattr(agent_input, "task_type", None) or "").strip().lower()
    if not task_type:
        return None

    if task_type == "demand_forecasting":
        desc = (getattr(agent_input, "task_description", None) or "").strip()
        req = (getattr(agent_input, "user_request", None) or "").strip()
        return desc or req or "demand forecast"

    if task_type == "sales_growth_analysis":
        desc = getattr(agent_input, "task_description", None) or ""
        req = getattr(agent_input, "user_request", None) or ""
        desc_dates = _ISO_DATE_RE.findall(desc)
        req_dates = _ISO_DATE_RE.findall(req)
        dates = desc_dates if len(desc_dates) >= 4 else req_dates
        if len(dates) >= 4:
            return (
                f"sales growth compare {dates[0]} to {dates[1]} "
                f"vs {dates[2]} to {dates[3]}"
            )
        return "sales growth compare"

    return _SALES_ROUTING_QUERIES.get(task_type)


def _prepare_sales_input(agent_input):
    """Prepare a non-mutated copy of AgentInput adapted for SalesAgent."""
    if not hasattr(agent_input, "model_copy"):
        return agent_input

    existing_context = getattr(agent_input, "context", None)
    enriched_context = dict(existing_context) if isinstance(existing_context, dict) else {}

    if not (enriched_context.get("start_date") and enriched_context.get("end_date")):
        raw_tp = getattr(agent_input, "time_period", None)
        tp_str = raw_tp if isinstance(raw_tp, str) else None
        fallback_text = " ".join(
            part
            for part in (
                getattr(agent_input, "task_description", None) or "",
                getattr(agent_input, "user_request", None) or "",
            )
            if part
        )
        start_date, end_date = extract_date_bounds(tp_str, fallback_text)
        if start_date and end_date:
            enriched_context.setdefault("start_date", start_date)
            enriched_context.setdefault("end_date", end_date)

    updates = {"context": enriched_context}
    routed_query = _build_sales_routing_query(agent_input)
    if routed_query is not None:
        updates["user_request"] = routed_query
        updates["task_description"] = routed_query

    return agent_input.model_copy(update=updates)


@lru_cache(maxsize=1)
def _get_marketing_agent():
    from app.agents.marketing.agent import MarketingAgent

    return MarketingAgent()


@lru_cache(maxsize=1)
def _get_finance_agent():
    from app.agents.finance.agent import FinanceAgent

    return FinanceAgent()


@lru_cache(maxsize=1)
def _get_inventory_agent():
    load_dotenv()
    os.environ.setdefault("GROQ_MODEL", "openai/gpt-oss-120b")

    from app.agents.inventory.agent import InventoryAgent

    return InventoryAgent()


@lru_cache(maxsize=1)
def _get_sales_agent():
    load_dotenv()

    from app.agents.sales.agent import SalesAgent

    return SalesAgent()


def execute_marketing_agent(agent_input):
    task_desc = (getattr(agent_input, "task_description", None) or "").strip()
    prepared_input = (
        agent_input.model_copy(update={"user_request": task_desc})
        if hasattr(agent_input, "model_copy") and task_desc
        else agent_input
    )
    return _get_marketing_agent().run(prepared_input)


def execute_finance_agent(agent_input):
    return _get_finance_agent().run(agent_input)


def _normalize_agent_name(result, expected_name: str):
    if hasattr(result, "model_copy") and getattr(result, "agent_name", None) != expected_name:
        return result.model_copy(update={"agent_name": expected_name})

    if isinstance(result, dict) and result.get("agent_name") != expected_name:
        return {**result, "agent_name": expected_name}

    return result


def execute_inventory_agent(agent_input):
    result = _get_inventory_agent().run(agent_input)
    expected_name = getattr(agent_input, "agent_name", None) or "InventoryAgent"
    return _normalize_agent_name(result, expected_name)


def execute_sales_agent(agent_input):
    prepared_input = _prepare_sales_input(agent_input)
    result = _get_sales_agent().run(prepared_input)
    expected_name = getattr(agent_input, "agent_name", None) or "SalesAgent"
    return _normalize_agent_name(result, expected_name)


AGENT_EXECUTORS = {
    "MarketingAgent": execute_marketing_agent,
    "FinanceAgent": execute_finance_agent,
    "InventoryAgent": execute_inventory_agent,
    "SalesAgent": execute_sales_agent,
}


def get_implemented_agents() -> set[str]:
    return set(AGENT_EXECUTORS.keys())


def get_agent_executor(agent_name: str):

    executor = AGENT_EXECUTORS.get(agent_name)

    if executor is None:
        raise ValueError(
            f"No executor registered for {agent_name}"
        )

    return executor
