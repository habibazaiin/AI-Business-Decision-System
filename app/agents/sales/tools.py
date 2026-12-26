"""Agent-callable tool wrappers for the Sales Agent capabilities.

Includes the 7 deterministic historical analytics tools plus structured per-product demand forecasting for Operations Research (OR).
"""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any, Literal, Optional

from sqlalchemy.engine import Engine

from app.agents.sales.analytics import (
    analyze_customer_purchases,
    analyze_demand_forecast,
    analyze_product_performance,
    analyze_revenue_trends,
    analyze_sales_growth,
    analyze_sales_performance,
    analyze_seasonality,
    identify_product_rankings,
)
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
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
) -> str:
    """Return overall sales KPIs (gross/net revenue, discounts, orders, AOV, quantity)."""
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    _validate_date_range(s, e, "sales_performance_tool")
    result = analyze_sales_performance(
        start_date=s,
        end_date=e,
        order_status=order_status,
        engine=_resolve_engine(engine),
    )
    return _to_json(result)


def revenue_trends_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    freq: Literal["daily", "monthly"] = "daily",
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
) -> str:
    """Return daily or monthly revenue trend series, peak/trough periods, and direction."""
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    _validate_date_range(s, e, "revenue_trends_tool")
    result = analyze_revenue_trends(
        start_date=s,
        end_date=e,
        freq=freq,
        order_status=order_status,
        engine=_resolve_engine(engine),
    )
    return _to_json(result)


def product_performance_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
) -> str:
    """Return per-product and per-category sales performance metrics."""
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    _validate_date_range(s, e, "product_performance_tool")
    result = analyze_product_performance(
        start_date=s,
        end_date=e,
        order_status=order_status,
        engine=_resolve_engine(engine),
    )
    return _to_json(result)


def product_rankings_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    top_n: int = 10,
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
) -> str:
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
        engine=_resolve_engine(engine),
    )
    return _to_json(result)


def sales_growth_tool(
    current_start: str,
    current_end: str,
    previous_start: str,
    previous_end: str,
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
) -> str:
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
        engine=_resolve_engine(engine),
    )
    return _to_json(result)


def customer_purchases_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    top_n: int = 10,
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
) -> str:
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
        engine=_resolve_engine(engine),
    )
    return _to_json(result)


def seasonality_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
) -> str:
    """Return day-of-week and monthly seasonality metrics with peak and lowest periods."""
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    _validate_date_range(s, e, "seasonality_tool")
    result = analyze_seasonality(
        start_date=s,
        end_date=e,
        order_status=order_status,
        engine=_resolve_engine(engine),
    )
    return _to_json(result)


def demand_forecasting_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    forecast_granularity: ForecastGranularity = "monthly",
    forecast_period: Optional[str] = None,
    product_id: Optional[str] = None,
    order_status: Optional[str] = "completed",
    min_history_days: int = 7,
    confidence_level: float = 0.95,
    engine: Optional[Engine] = None,
) -> str:
    """Return structured per-product demand forecasts with statistical prediction intervals for OR."""
    s = _parse_date(start_date)
    e = _parse_date(end_date)
    _validate_date_range(s, e, "demand_forecasting_tool")
    result = analyze_demand_forecast(
        start_date=s,
        end_date=e,
        forecast_granularity=forecast_granularity,
        forecast_period=forecast_period,
        product_id=product_id,
        order_status=order_status,
        min_history_days=min_history_days,
        confidence_level=confidence_level,
        engine=_resolve_engine(engine),
    )
    return _to_json(result)


SALES_TOOLS = [
    sales_performance_tool,
    revenue_trends_tool,
    product_performance_tool,
    product_rankings_tool,
    sales_growth_tool,
    customer_purchases_tool,
    seasonality_tool,
    demand_forecasting_tool,
]
