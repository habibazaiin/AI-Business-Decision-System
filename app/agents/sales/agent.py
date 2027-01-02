"""Sales Agent implementation inheriting from BaseAgent."""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any, Optional

from sqlalchemy.engine import Engine

from app.agents.base_agent import BaseAgent
from app.agents.sales.analytics import (
    DEFAULT_ORDER_STATUSES,
    InsufficientHistoricalDataError)
from app.agents.sales.prompts import (
    SALES_JSON_FORMAT_INSTRUCTIONS,
    SALES_SYSTEM_PROMPT)
from app.agents.sales.tools import (
    SALES_TOOLS,
    customer_purchases_tool,
    demand_forecasting_tool,
    product_performance_tool,
    product_rankings_tool,
    revenue_trends_tool,
    sales_growth_tool,
    sales_performance_tool,
    seasonality_tool)
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentError, AgentOutput, Finding, Recommendation
from app.data.db import get_db_engine

_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")

_CAPABILITY_TO_TOOL: dict[str, str] = {
    "sales_performance_analysis": "sales_performance_tool",
    "sales_performance": "sales_performance_tool",
    "revenue_trend_analysis": "revenue_trends_tool",
    "revenue_trends": "revenue_trends_tool",
    "product_performance_analysis": "product_performance_tool",
    "product_performance": "product_performance_tool",
    "best_selling_low_selling_product_identification": "product_rankings_tool",
    "product_rankings": "product_rankings_tool",
    "sales_growth_analysis": "sales_growth_tool",
    "sales_growth": "sales_growth_tool",
    "customer_purchase_analysis": "customer_purchases_tool",
    "customer_purchases": "customer_purchases_tool",
    "sales_trend_seasonality_analysis": "seasonality_tool",
    "seasonality": "seasonality_tool",
    "demand_forecasting": "demand_forecasting_tool",
}


def _extract_dates(text: str) -> list[str]:
    return _DATE_RE.findall(text or "")


def _default_window() -> tuple[str, str]:
    return ("2025-01-01", "2025-01-31")


def _make_finding(
    title: str,
    detail: str,
    metric: Any = None,
    evidence: Optional[list[str]] = None) -> Finding:
    fields = Finding.model_fields
    payload: dict[str, Any] = {}
    if "title" in fields:
        payload["title"] = title
    elif "name" in fields:
        payload["name"] = title
    if "detail" in fields:
        payload["detail"] = detail
    elif "description" in fields:
        payload["description"] = detail
    elif "summary" in fields:
        payload["summary"] = detail
    if "metric" in fields and metric is not None:
        payload["metric"] = metric
    elif "value" in fields and metric is not None:
        payload["value"] = metric
    if "evidence" in fields and evidence is not None:
        payload["evidence"] = evidence
    return Finding(**payload)


def _make_recommendation(action: str, rationale: str = "") -> Recommendation:
    fields = Recommendation.model_fields
    payload: dict[str, Any] = {}
    if "action" in fields:
        payload["action"] = action
    elif "title" in fields:
        payload["title"] = action
    if "rationale" in fields:
        payload["rationale"] = rationale
    elif "reason" in fields:
        payload["reason"] = rationale
    elif "description" in fields:
        payload["description"] = rationale
    return Recommendation(**payload)


def _make_error(code: str, message: str) -> AgentError:
    fields = AgentError.model_fields
    payload: dict[str, Any] = {}
    if "code" in fields:
        payload["code"] = code
    if "message" in fields:
        payload["message"] = message
    elif "detail" in fields:
        payload["detail"] = message
    return AgentError(**payload)


def _build_output(
    agent_input: AgentInput,
    agent_name: str,
    status: str,
    summary: str,
    findings: Optional[list[Finding]] = None,
    recommendations: Optional[list[Recommendation]] = None,
    data: Optional[dict[str, Any]] = None,
    errors: Optional[list[AgentError]] = None,
    metrics: Optional[dict[str, Any]] = None,
    assumptions: Optional[list[str]] = None,
    risks: Optional[list[str]] = None) -> AgentOutput:
    out_fields = AgentOutput.model_fields
    payload: dict[str, Any] = {}

    if "request_id" in out_fields:
        payload["request_id"] = getattr(agent_input, "request_id", "req-unknown")
    if "task_id" in out_fields:
        payload["task_id"] = getattr(agent_input, "task_id", "task-unknown")
    if "agent_name" in out_fields:
        payload["agent_name"] = agent_name
    if "status" in out_fields:
        payload["status"] = status
    if "summary" in out_fields:
        payload["summary"] = summary
    if "findings" in out_fields and findings is not None:
        payload["findings"] = findings
    if "recommendations" in out_fields and recommendations is not None:
        payload["recommendations"] = recommendations
    if "data" in out_fields and data is not None:
        payload["data"] = data
    elif "raw_data" in out_fields and data is not None:
        payload["raw_data"] = data
    if "errors" in out_fields and errors is not None:
        payload["errors"] = errors
    if "metrics" in out_fields and metrics is not None:
        payload["metrics"] = metrics
    if "assumptions" in out_fields and assumptions is not None:
        payload["assumptions"] = assumptions
    if "risks" in out_fields and risks is not None:
        payload["risks"] = risks

    return AgentOutput(**payload)


class SalesAgent(BaseAgent):
    name: str = "sales_agent"
    system_prompt: str = SALES_SYSTEM_PROMPT
    format_instructions: str = SALES_JSON_FORMAT_INSTRUCTIONS
    tools = SALES_TOOLS

    def __init__(self, engine: Optional[Engine] = None) -> None:
        self.engine = engine

    def _get_engine(self) -> Engine:
        return self.engine if self.engine is not None else get_db_engine()

    def _extract_query_and_filters(self, agent_input: AgentInput) -> tuple[str, dict[str, Any]]:
        parts: list[str] = []
        for attr in ("user_request", "objective", "task_description", "query", "question", "prompt", "task", "message"):
            val = getattr(agent_input, attr, None)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
                break
        desc = getattr(agent_input, "task_description", None)
        if isinstance(desc, str) and desc.strip() and desc.strip() not in parts:
            parts.append(desc.strip())
        query = " ".join(parts).strip()

        filters: dict[str, Any] = {}
        for attr in ("constraints", "metadata", "params", "context", "filters"):
            val = getattr(agent_input, attr, None)
            if isinstance(val, dict):
                filters.update(val)

        time_period = getattr(agent_input, "time_period", None)
        if isinstance(time_period, dict):
            filters.setdefault("start_date", time_period.get("start_date"))
            filters.setdefault("end_date", time_period.get("end_date"))
        elif time_period is not None:
            filters.setdefault("start_date", getattr(time_period, "start_date", None))
            filters.setdefault("end_date", getattr(time_period, "end_date", None))

        task_type = getattr(agent_input, "task_type", None)
        if isinstance(task_type, str) and task_type.strip():
            filters.setdefault("_task_type", task_type.strip().lower())
        return query, filters

    def _select_and_run_tool(self, query: str, filters: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        q = query.lower()
        engine = self._get_engine()
        dates = _extract_dates(query)

        start_date = filters.get("start_date") or (dates[0] if len(dates) >= 1 else None)
        end_date = filters.get("end_date") or (dates[1] if len(dates) >= 2 else None)
        if not start_date or not end_date:
            start_date, end_date = _default_window()

        order_status = filters.get("order_status")
        if order_status is None:
            if "delivered" in q :
                order_status = "delivered"
            else:
                # Compatibility: Olist/Supabase uses 'delivered' while legacy datasets use 'completed'.
                order_status = list(DEFAULT_ORDER_STATUSES)
        top_n = int(filters.get("top_n", 10))

        task_type = str(filters.get("_task_type") or "").strip().lower()
        mapped_tool = _CAPABILITY_TO_TOOL.get(task_type)

        if mapped_tool is None:
            if any(
                k in q
                for k in (
                    "forecast",
                    "demand prediction",
                    "predict demand")
            ):
                mapped_tool = "demand_forecasting_tool"
            elif any(k in q for k in ("growth", "compare", "vs", "previous")):
                mapped_tool = "sales_growth_tool"
            elif any(
                k in q
                for k in (
                    "trend",
                    "revenue trend",
                    "daily revenue",
                    "monthly revenue",
                    "series")
            ):
                mapped_tool = "revenue_trends_tool"
            elif any(k in q for k in ("season", "day of week", "weekday", "month")):
                mapped_tool = "seasonality_tool"
            elif any(k in q for k in ("daily", "monthly")):
                mapped_tool = "revenue_trends_tool"
            elif any(k in q for k in ("customer", "segment", "vip")):
                mapped_tool = "customer_purchases_tool"
            elif any(k in q for k in ("top", "best", "lowest", "zero", "rank")):
                mapped_tool = "product_rankings_tool"
            elif any(k in q for k in ("product", "category")):
                mapped_tool = "product_performance_tool"
            else:
                mapped_tool = "sales_performance_tool"

        if mapped_tool == "demand_forecasting_tool":
            granularity = filters.get("forecast_granularity") or filters.get("granularity")
            raw_horizon = filters.get("horizon_days")
            horizon_days = int(raw_horizon) if raw_horizon is not None else None
            if not granularity and horizon_days is None:
                if "daily" in q :
                    granularity = "daily"
                elif "weekly" in q :
                    granularity = "weekly"
                else:
                    granularity = "monthly"
            forecast_period = filters.get("forecast_period") or filters.get("target_period")
            product_id = filters.get("product_id")
            category = filters.get("category")
            model_type = filters.get("model_type", "current_stat")
            min_history_days = int(filters.get("min_history_days", 7))
            confidence_level = float(filters.get("confidence_level", 0.95))
            raw = demand_forecasting_tool(
                start_date=start_date,
                end_date=end_date,
                forecast_granularity=granularity,
                forecast_period=forecast_period,
                product_id=product_id,
                category=category,
                order_status=order_status,
                min_history_days=min_history_days,
                confidence_level=confidence_level,
                model_type=model_type,
                horizon_days=horizon_days,
                engine=engine)
            return "demand_forecasting_tool", json.loads(raw)

        if mapped_tool == "sales_growth_tool":
            if len(dates) >= 4:
                cs, ce, ps, pe = dates[0], dates[1], dates[2], dates[3]
            else:
                cs, ce = start_date, end_date
                d_start = date.fromisoformat(cs)
                d_end = date.fromisoformat(ce)
                span = timedelta(days=max((d_end - d_start).days, 1))
                pe = (d_start - timedelta(days=1)).isoformat()
                ps = (d_start - span).isoformat()
            raw = sales_growth_tool(cs, ce, ps, pe, order_status=order_status, engine=engine)
            return "sales_growth_tool", json.loads(raw)

        if mapped_tool == "revenue_trends_tool":
            freq = filters.get("freq") or ("monthly" if "month" in q  else "daily")
            raw = revenue_trends_tool(
                start_date, end_date, freq=freq, order_status=order_status, engine=engine
            )
            return "revenue_trends_tool", json.loads(raw)

        if mapped_tool == "seasonality_tool":
            raw = seasonality_tool(start_date, end_date, order_status=order_status, engine=engine)
            return "seasonality_tool", json.loads(raw)

        if mapped_tool == "customer_purchases_tool":
            raw = customer_purchases_tool(
                start_date, end_date, top_n=top_n, order_status=order_status, engine=engine
            )
            return "customer_purchases_tool", json.loads(raw)

        if mapped_tool == "product_rankings_tool":
            raw = product_rankings_tool(
                start_date, end_date, top_n=top_n, order_status=order_status, engine=engine
            )
            return "product_rankings_tool", json.loads(raw)

        if mapped_tool == "product_performance_tool":
            raw = product_performance_tool(
                start_date, end_date, order_status=order_status, engine=engine
            )
            return "product_performance_tool", json.loads(raw)

        raw = sales_performance_tool(
            start_date, end_date, order_status=order_status, engine=engine
        )
        return "sales_performance_tool", json.loads(raw)

    def _build_findings_and_summary(
        self, tool_name: str, data: dict[str, Any]
    ) -> tuple[str, list[Finding], list[Recommendation]]:
        if tool_name == "sales_performance_tool":
            summary = (
                f"Orders: {data.get('total_orders', 0)}, "
                f"Net Revenue: {data.get('net_revenue', 0.0)}, "
                f"AOV: {data.get('avg_order_value', 0.0)}"
            )
            findings = [
                _make_finding(
                    "Sales KPIs",
                    summary,
                    metric=data.get("net_revenue"))
            ]
            recs = [
                _make_recommendation(
                    "Monitor discount rate and AOV across completed orders",
                    f"Current discount rate is {data.get('discount_rate_pct', 0.0)}%.")
            ]
            return summary, findings, recs

        if tool_name == "revenue_trends_tool":
            peak = data.get("peak_period") or {}
            summary = (
                f"Direction: {data.get('direction', 'flat')}, "
                f"Periods: {len(data.get('series', []))}, "
                f"Peak: {peak.get('period')} ({peak.get('net_revenue')})"
            )
            findings = [_make_finding("Revenue Trend", summary, metric=data.get("start_to_end_change_pct"))]
            recs = [_make_recommendation("Investigate peak revenue drivers and promo windows")]
            return summary, findings, recs

        if tool_name == "product_performance_tool":
            summary = (
                f"Products: {len(data.get('products', []))}, "
                f"Categories: {len(data.get('by_category', []))}"
            )
            findings = [_make_finding("Product Performance", summary)]
            recs = [_make_recommendation("Focus inventory on top-performing categories")]
            return summary, findings, recs

        if tool_name == "product_rankings_tool":
            active_zero = len(data.get("active_zero_sales_products", []))
            inactive = len(data.get("inactive_products", []))
            summary = (
                f"Top ranked: {len(data.get('best_selling_by_quantity', []))}, "
                f"Active zero-sales: {active_zero}, Inactive: {inactive}"
            )
            findings = [_make_finding("Product Rankings", summary)]
            recs = [_make_recommendation("Review active zero-sales SKUs before restocking")]
            return summary, findings, recs

        if tool_name == "sales_growth_tool":
            rates = data.get("growth_rates_pct") or {}
            summary = (
                f"Net revenue growth: {rates.get('net_revenue_growth_pct')}%, "
                f"Orders growth: {rates.get('orders_growth_pct')}%"
            )
            findings = [_make_finding("Sales Growth", summary, metric=rates.get("net_revenue_growth_pct"))]
            recs = [_make_recommendation("Compare discount changes between current and prior periods")]
            return summary, findings, recs

        if tool_name == "customer_purchases_tool":
            summary = (
                f"Active customers: {data.get('active_customers', 0)}/{data.get('total_customers', 0)}, "
                f"Segments: {len(data.get('segments', []))}"
            )
            findings = [_make_finding("Customer Purchases", summary)]
            recs = [_make_recommendation("Target high-value customer segments with retention offers")]
            return summary, findings, recs

        if tool_name == "demand_forecasting_tool":
            forecasts = data.get("forecasts") or []
            period = data.get("forecast_period")
            granularity = data.get("forecast_granularity")
            total_demand = round(
                sum(float(f.get("predicted_demand", 0.0)) for f in forecasts), 2
            )
            total_expected_rev = round(
                sum(
                    float(f.get("predicted_demand", 0.0))
                    * float(f.get("expected_selling_price", 0.0))
                    for f in forecasts
                ),
                2)
            wh_avail = data.get("warehouse_data_available", False)
            wh_note = (
                " Warehouse breakdown included."
                if wh_avail
                else " Warehouse breakdown unavailable (no warehouse column in sales records)."
            )
            summary = (
                f"Demand forecast ({granularity}, period {period}) for {len(forecasts)} products: "
                f"total predicted demand {total_demand} units, expected revenue {total_expected_rev}."
                f"{wh_note}"
            )
            findings = [
                _make_finding(
                    f"Demand Forecast Overview ({period})",
                    summary,
                    metric=total_demand,
                    evidence=[
                        f"Granularity: {granularity}",
                        f"Products forecasted: {len(forecasts)}",
                        f"Model: {data.get('model_method')}",
                        f"Warehouse data available: {wh_avail}"])
            ]
            for item in forecasts:
                pid = item.get("product_id")
                pred = item.get("predicted_demand")
                lb = item.get("forecast_lower_bound")
                ub = item.get("forecast_upper_bound")
                conf = item.get("forecast_confidence")
                price = item.get("expected_selling_price")
                regions = item.get("demand_by_region")
                ev = [
                    f"Period: {item.get('forecast_period')} ({item.get('forecast_granularity')})",
                    f"Interval: [{lb}, {ub}]",
                    f"Confidence: {conf}",
                    f"Expected selling price: {price}"]
                if isinstance(regions, dict) and regions:
                    ev.append(f"Regions: {len(regions)}")
                findings.append(
                    _make_finding(
                        f"Product Forecast: {pid}",
                        (
                            f"{pid}: predicted={pred}, interval=[{lb}, {ub}], "
                            f"confidence={conf}, expected_price={price}"
                        ),
                        metric=pred,
                        evidence=ev)
                )
            recs = [
                _make_recommendation(
                    "Feed per-product demand intervals and expected prices into OR profit/inventory optimization",
                    (
                        "Use forecast_lower_bound and forecast_upper_bound for safety-stock "
                        "and scenario sensitivity."
                    ))
            ]
            if not wh_avail:
                recs.append(
                    _make_recommendation(
                        "Combine SalesAgent regional forecasts with InventoryAgent warehouse mappings",
                        "Sales order tables do not expose an explicit warehouse column.")
                )
            return summary, findings, recs

        peak_d = (data.get("peak_day_of_week") or {}).get("day_of_week")
        low_d = (data.get("lowest_day_of_week") or {}).get("day_of_week")
        summary = f"Peak day: {peak_d}, Lowest day: {low_d}"
        findings = [_make_finding("Seasonality", summary)]
        recs = [_make_recommendation("Align campaigns with peak sales days")]
        return summary, findings, recs

    def run(self, agent_input: AgentInput) -> AgentOutput:
        query, filters = self._extract_query_and_filters(agent_input)

        try:
            tool_name, data = self._select_and_run_tool(query, filters)
            if (
                tool_name == "demand_forecasting_tool"
                and data.get("status") == "INSUFFICIENT_HISTORICAL_DATA"
            ):
                err_info = data.get("error") or {}
                err_code = err_info.get("code", "INSUFFICIENT_HISTORICAL_DATA")
                err_msg = err_info.get(
                    "message",
                    "Insufficient historical sales data for demand forecasting.")
                err = _make_error(err_code, err_msg)
                return _build_output(
                    agent_input=agent_input,
                    agent_name=self.name,
                    status="failed",
                    summary=f"Demand forecasting failed due to insufficient historical data: {err_msg}",
                    data={"tool": tool_name, "result": data},
                    errors=[err],
                    assumptions=data.get("assumptions") or [],
                    risks=data.get("data_gaps") or [])

            summary, findings, recs = self._build_findings_and_summary(tool_name, data)
            extra_kwargs: dict[str, Any] = {}
            if tool_name == "demand_forecasting_tool":
                forecasts = data.get("forecasts") or []
                extra_kwargs["assumptions"] = data.get("assumptions") or []
                extra_kwargs["risks"] = data.get("data_gaps") or []
                extra_kwargs["metrics"] = {
                    "products_forecasted": len(forecasts),
                    "total_predicted_demand": round(
                        sum(float(f.get("predicted_demand", 0.0)) for f in forecasts), 2
                    ),
                    "forecast_period": data.get("forecast_period"),
                    "forecast_granularity": data.get("forecast_granularity"),
                    "model_method": data.get("model_method"),
                    "fallback_used": data.get("fallback_used", False),
                    "warehouse_data_available": data.get("warehouse_data_available", False),
                }
                if data.get("horizon_days_requested") is not None:
                    extra_kwargs["metrics"]["horizon_days_requested"] = data.get(
                        "horizon_days_requested"
                    )
                    extra_kwargs["metrics"]["horizon_note"] = data.get("horizon_note")
            return _build_output(
                agent_input=agent_input,
                agent_name=self.name,
                status="completed",
                summary=summary,
                findings=findings,
                recommendations=recs,
                data={"tool": tool_name, "result": data},
                **extra_kwargs)
        except InsufficientHistoricalDataError as exc:
            err = _make_error("INSUFFICIENT_HISTORICAL_DATA", str(exc))
            return _build_output(
                agent_input=agent_input,
                agent_name=self.name,
                status="failed",
                summary=f"Demand forecasting failed due to insufficient historical data: {exc}",
                errors=[err])
        except Exception as exc:
            err = _make_error("SALES_AGENT_ERROR", str(exc))
            return _build_output(
                agent_input=agent_input,
                agent_name=self.name,
                status="failed",
                summary=f"Sales analysis failed: {exc}",
                errors=[err])
