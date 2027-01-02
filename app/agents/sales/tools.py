"""Agent-callable tool wrappers for the Sales Agent capabilities.

Includes the 7 deterministic historical analytics tools plus structured per-product demand forecasting for Operations Research (OR).
"""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any, Literal, Optional

from sqlalchemy.engine import Engine

from app.agents.sales.analytics import (
    DEFAULT_ORDER_STATUSES,
    ForecastModelType,
    InsufficientHistoricalDataError,
    OrderStatusFilter,
    analyze_customer_purchases,
    analyze_demand_forecast,
    analyze_product_performance,
    analyze_revenue_trends,
    analyze_sales_growth,
    analyze_sales_performance,
    analyze_seasonality,
    identify_product_rankings)
from app.data.schemas.sales_forecast_schema import ForecastGranularity
from app.data.db import get_db_engine


def _parse_date(value: Optional[date | str]) -> Optional[date]:
    if value is None or isinstance(value, date):
        return value
    return datetime.strptime(value.strip(), "%Y-%m-%d").date()


def _validate_date_range(start: Optional[date], end: Optional[date], label: str) -> None:
    if start is not None and end is not None and start > end:
        raise ValueError(f"{label}: start_date ({start}) cannot be after end_date ({end}).")


def _validate_top_n(top_n: int) -> int:
    if top_n < 1:
        raise ValueError("top_n must be greater than or equal to 1.")
    return top_n


def _resolve_engine(engine: Optional[Engine] = None) -> Engine:
    return engine if engine is not None else get_db_engine()


def _to_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, default=str, ensure_ascii=False)


def sales_performance_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    # Compatibility: Olist/Supabase uses 'delivered' while legacy datasets use 'completed'.
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None) -> str:
    """Return overall sales KPIs (gross/net revenue, discounts, orders, AOV, quantity)."""
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    _validate_date_range(s, e, "sales_performance_tool")
    result = analyze_sales_performance(
        start_date=s,
        end_date=e,
        order_status=order_status,
        engine=_resolve_engine(engine))
    return _to_json(result)


def revenue_trends_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    freq: Literal["daily", "monthly"] = "daily",
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None) -> str:
    """Return daily or monthly revenue trend series, peak/trough periods, and direction."""
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    _validate_date_range(s, e, "revenue_trends_tool")
    result = analyze_revenue_trends(
        start_date=s,
        end_date=e,
        freq=freq,
        order_status=order_status,
        engine=_resolve_engine(engine))
    return _to_json(result)


def product_performance_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None) -> str:
    """Return per-product and per-category sales performance metrics."""
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    _validate_date_range(s, e, "product_performance_tool")
    result = analyze_product_performance(
        start_date=s,
        end_date=e,
        order_status=order_status,
        engine=_resolve_engine(engine))
    return _to_json(result)


def product_rankings_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    top_n: int = 10,
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None) -> str:
    """Return best-selling, highest-revenue, low-selling, active zero-sales, and inactive products."""
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    _validate_date_range(s, e, "product_rankings_tool")
    n = _validate_top_n(top_n)
    result = identify_product_rankings(
        start_date=s,
        end_date=e,
        top_n=n,
        order_status=order_status,
        engine=_resolve_engine(engine))
    return _to_json(result)


def sales_growth_tool(
    current_start: str,
    current_end: str,
    previous_start: str,
    previous_end: str,
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None) -> str:
    """Compare two date windows and return revenue, quantity, and order growth percentages."""
    cs = _parse_date(current_start)
    ce = _parse_date(current_end)
    ps = _parse_date(previous_start)
    pe = _parse_date(previous_end)
    _validate_date_range(cs, ce, "sales_growth_tool (current)")
    _validate_date_range(ps, pe, "sales_growth_tool (previous)")
    result = analyze_sales_growth(
        current_start=cs,
        current_end=ce,
        previous_start=ps,
        previous_end=pe,
        order_status=order_status,
        engine=_resolve_engine(engine))
    return _to_json(result)


def customer_purchases_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    top_n: int = 10,
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None) -> str:
    """Return active/total customer counts, top customers, and segment breakdowns."""
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    _validate_date_range(s, e, "customer_purchases_tool")
    n = _validate_top_n(top_n)
    result = analyze_customer_purchases(
        start_date=s,
        end_date=e,
        top_n=n,
        order_status=order_status,
        engine=_resolve_engine(engine))
    return _to_json(result)


def seasonality_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None) -> str:
    """Return day-of-week and monthly seasonality metrics with peak and lowest periods."""
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    _validate_date_range(s, e, "seasonality_tool")
    result = analyze_seasonality(
        start_date=s,
        end_date=e,
        order_status=order_status,
        engine=_resolve_engine(engine))
    return _to_json(result)


def demand_forecasting_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    forecast_granularity: Optional[ForecastGranularity] = None,
    forecast_period: Optional[str] = None,
    product_id: Optional[str] = None,
    category: Optional[str] = None,
    # Compatibility: Olist/Supabase uses 'delivered' while legacy datasets use 'completed'.
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    min_history_days: int = 7,
    confidence_level: float = 0.95,
    model_type: ForecastModelType = "current_stat",
    horizon_days: Optional[int] = None,
    engine: Optional[Engine] = None) -> str:
    """Return structured per-product demand forecasts with statistical intervals for OR.

    Handles INSUFFICIENT_HISTORICAL_DATA gracefully in JSON without raising exceptions.
    """
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    _validate_date_range(s, e, "demand_forecasting_tool")
    try:
        result = analyze_demand_forecast(
            start_date=s,
            end_date=e,
            forecast_granularity=forecast_granularity,
            forecast_period=forecast_period,
            product_id=product_id,
            category=category,
            order_status=order_status,
            min_history_days=min_history_days,
            confidence_level=confidence_level,
            model_type=model_type,
            horizon_days=horizon_days,
            engine=_resolve_engine(engine))
    except InsufficientHistoricalDataError as exc:
        return _to_json(
            {
                "capability": "demand_forecasting",
                "status": "INSUFFICIENT_HISTORICAL_DATA",
                "error": {
                    "code": "INSUFFICIENT_HISTORICAL_DATA",
                    "message": str(exc),
                },
                "forecast_period": forecast_period,
                "forecast_granularity": forecast_granularity or "monthly",
                "history_window": {
                    "start_date": start_date,
                    "end_date": end_date,
                },
                "filters": {
                    "product_id": product_id,
                    "category": category,
                    "order_status": list(order_status) if isinstance(order_status, (list, tuple)) else order_status,
                },
                "model_method": model_type,
                "fallback_used": True,
                "fallback_reason": str(exc),
                "warehouse_data_available": False,
                "data_gaps": [str(exc)],
                "assumptions": [
                    "Returned empty structured forecast calmly because historical records were insufficient."
                ],
                "forecasts": [],
            }
        )

    fallback_lines = [
        line
        for line in (result.get("assumptions") or [])
        if line.startswith("Statistical fallback applied:")
    ]
    horizon_lines = [
        line
        for line in (result.get("assumptions") or [])
        if ("horizon_days=" in line)
    ]
    result["status"] = "completed"
    result["fallback_used"] = bool(fallback_lines) or ("fallback" in str(result.get("model_method", "")))
    result["fallback_reason"] = fallback_lines[0] if fallback_lines else None
    if horizon_days is not None:
        result["horizon_days_requested"] = int(horizon_days)
        result["horizon_note"] = horizon_lines[0] if horizon_lines else None
    return _to_json(result)


demand_forecasting = demand_forecasting_tool


SALES_TOOLS = [
    sales_performance_tool,
    revenue_trends_tool,
    product_performance_tool,
    product_rankings_tool,
    sales_growth_tool,
    customer_purchases_tool,
    seasonality_tool,
    demand_forecasting_tool]
