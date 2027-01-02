"""Deterministic sales analytics for the Sales Agent capabilities.

Uses outputs from sales_loader with pandas/Decimal normalization.
Includes structured per-product demand forecasting for Operations Research (OR).
"""

from __future__ import annotations

import calendar
import math
from datetime import date, timedelta
from decimal import Decimal
from statistics import NormalDist
from typing import Any, Callable, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sqlalchemy.engine import Engine

from app.data.schemas.sales_forecast_schema import (
    DemandForecastResult,
    ForecastGranularity,
    ProductDemandForecast)
from app.data.schemas.sales_schema import SalesQueryFilters
from app.data.sources.sales_loader import (
    load_customer_summary,
    load_daily_product_sales,
    load_order_summary,
    load_product_demand_history,
    load_product_summary)


ForecastModelType = Literal["current_stat", "ridge_lag_cal", "auto"]
OrderStatusFilter = Optional[Union[str, Sequence[str]]]

# Compatibility: Olist/Supabase uses 'delivered' while legacy datasets use 'completed'.
DEFAULT_ORDER_STATUSES: tuple[str, ...] = ("completed", "delivered")


class SalesAnalyticsError(Exception):
    """Raised when a sales analytics computation fails."""


class InsufficientHistoricalDataError(SalesAnalyticsError):
    """Raised when historical data is insufficient for statistical demand forecasting."""


def _to_float(value: Any) -> float:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return 0.0
    if isinstance(value, Decimal):
        return float(value)
    return float(value)


def _pct_change(current: float, previous: float) -> Optional[float]:
    if previous == 0:
        return None
    return round(((current - previous) / previous) * 100.0, 2)


def _normalize_numeric_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = out[col].apply(_to_float)
    return out


def _normalize_order_statuses(order_status: OrderStatusFilter) -> list[str]:
    """Normalize single, comma-separated, or sequence order_status values."""
    if order_status is None:
        return list(DEFAULT_ORDER_STATUSES)
    if isinstance(order_status, str):
        parts = [p.strip() for p in order_status.split(",") if p.strip()]
        return parts or list(DEFAULT_ORDER_STATUSES)
    cleaned = [str(s).strip() for s in order_status if str(s).strip()]
    return cleaned or list(DEFAULT_ORDER_STATUSES)


def _build_filters(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    product_id: Optional[str] = None,
    customer_id: Optional[str] = None,
    order_status: Optional[str] = "completed") -> SalesQueryFilters:
    return SalesQueryFilters(
        start_date=start_date,
        end_date=end_date,
        product_id=product_id,
        customer_id=customer_id,
        order_status=order_status)


def _load_multi_status(
    loader_fn: Callable[[SalesQueryFilters, Optional[Engine]], pd.DataFrame],
    *,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    product_id: Optional[str] = None,
    customer_id: Optional[str] = None,
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None,
    group_cols: Optional[list[str]] = None,
    sum_cols: Optional[list[str]] = None,
    sort_cols: Optional[list[str]] = None) -> pd.DataFrame:
    """Query sales_loader across one or more order statuses without modifying sales_loader."""
    statuses = _normalize_order_statuses(order_status)
    frames: list[pd.DataFrame] = []
    template_df: Optional[pd.DataFrame] = None

    for st in statuses:
        f = _build_filters(
            start_date=start_date,
            end_date=end_date,
            product_id=product_id,
            customer_id=customer_id,
            order_status=st)
        part = loader_fn(f, engine=engine)
        if template_df is None:
            template_df = part
        if not part.empty:
            frames.append(part)

    if not frames:
        return template_df if template_df is not None else pd.DataFrame()
    if len(frames) == 1:
        return frames[0]

    combined = pd.concat(frames, ignore_index=True)
    if group_cols and sum_cols:
        avail_groups = [c for c in group_cols if c in combined.columns]
        avail_sums = [c for c in sum_cols if c in combined.columns]
        if avail_groups and avail_sums:
            combined = _normalize_numeric_cols(combined, avail_sums)
            combined = combined.groupby(avail_groups, as_index=False, dropna=False)[avail_sums].sum()
    if sort_cols:
        avail_sorts = [c for c in sort_cols if c in combined.columns]
        if avail_sorts:
            combined = combined.sort_values(avail_sorts).reset_index(drop=True)
    return combined


def analyze_sales_performance(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None,
    orders_df: Optional[pd.DataFrame] = None) -> dict[str, Any]:
    statuses = _normalize_order_statuses(order_status)
    filters_dict = {
        "start_date": start_date.isoformat() if start_date else None,
        "end_date": end_date.isoformat() if end_date else None,
        "product_id": None,
        "customer_id": None,
        "order_status": statuses if len(statuses) > 1 else statuses[0],
    }
    df = (
        orders_df
        if orders_df is not None
        else _load_multi_status(
            load_order_summary,
            start_date=start_date,
            end_date=end_date,
            order_status=statuses,
            engine=engine,
            sort_cols=["order_date"])
    )

    if df.empty:
        return {
            "capability": "sales_performance",
            "filters": filters_dict,
            "gross_revenue": 0.0,
            "total_discount": 0.0,
            "net_revenue": 0.0,
            "total_orders": 0,
            "total_quantity_sold": 0,
            "avg_order_value": 0.0,
            "discount_rate_pct": 0.0,
        }

    df = _normalize_numeric_cols(
        df, ["gross_revenue", "total_discount", "net_revenue", "total_quantity"]
    )
    gross = round(float(df["gross_revenue"].sum()), 2)
    discount = round(float(df["total_discount"].sum()), 2)
    net = round(float(df["net_revenue"].sum()), 2)
    orders_count = int(df["order_id"].nunique()) if "order_id" in df.columns else int(len(df))
    qty = int(df["total_quantity"].sum())
    aov = round(net / orders_count, 2) if orders_count else 0.0
    discount_rate = round((discount / gross) * 100.0, 2) if gross else 0.0

    return {
        "capability": "sales_performance",
        "filters": filters_dict,
        "gross_revenue": gross,
        "total_discount": discount,
        "net_revenue": net,
        "total_orders": orders_count,
        "total_quantity_sold": qty,
        "avg_order_value": aov,
        "discount_rate_pct": discount_rate,
    }


def analyze_revenue_trends(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    freq: Literal["daily", "monthly"] = "daily",
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None,
    daily_df: Optional[pd.DataFrame] = None) -> dict[str, Any]:
    df = (
        daily_df
        if daily_df is not None
        else _load_multi_status(
            load_daily_product_sales,
            start_date=start_date,
            end_date=end_date,
            order_status=order_status,
            engine=engine,
            group_cols=["sale_date", "product_id", "product_name", "category"],
            sum_cols=["total_quantity", "gross_revenue", "total_discount", "net_revenue", "order_count"],
            sort_cols=["sale_date", "product_id"])
    )

    if df.empty:
        return {
            "capability": "revenue_trends",
            "freq": freq,
            "series": [],
            "peak_period": None,
            "trough_period": None,
            "start_to_end_change_pct": None,
            "direction": "flat",
        }

    df = df.copy()
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    df = _normalize_numeric_cols(
        df, ["gross_revenue", "total_discount", "net_revenue", "total_quantity", "order_count"]
    )

    if freq == "monthly":
        df["period"] = df["sale_date"].dt.to_period("M").astype(str)
    else:
        df["period"] = df["sale_date"].dt.strftime("%Y-%m-%d")

    grouped = (
        df.groupby("period", as_index=False)
        .agg(
            gross_revenue=("gross_revenue", "sum"),
            total_discount=("total_discount", "sum"),
            net_revenue=("net_revenue", "sum"),
            line_order_mentions=("order_count", "sum"),
            quantity_sold=("total_quantity", "sum"))
        .sort_values("period")
    )

    series = [
        {
            "period": row["period"],
            "gross_revenue": round(float(row["gross_revenue"]), 2),
            "total_discount": round(float(row["total_discount"]), 2),
            "net_revenue": round(float(row["net_revenue"]), 2),
            "line_order_mentions": int(row["line_order_mentions"]),
            "quantity_sold": int(row["quantity_sold"]),
        }
        for _, row in grouped.iterrows()
    ]

    peak = max(series, key=lambda r: r["net_revenue"])
    trough = min(series, key=lambda r: r["net_revenue"])
    change_pct = _pct_change(series[-1]["net_revenue"], series[0]["net_revenue"])

    if change_pct is None or abs(change_pct) < 1.0:
        direction = "flat"
    elif change_pct > 0:
        direction = "upward"
    else:
        direction = "downward"

    return {
        "capability": "revenue_trends",
        "freq": freq,
        "series": series,
        "peak_period": peak,
        "trough_period": trough,
        "start_to_end_change_pct": change_pct,
        "direction": direction,
        "note": "line_order_mentions sums per-product order counts and may double-count multi-product orders.",
    }


def analyze_product_performance(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None,
    products_df: Optional[pd.DataFrame] = None) -> dict[str, Any]:
    df = (
        products_df
        if products_df is not None
        else _load_multi_status(
            load_product_summary,
            start_date=start_date,
            end_date=end_date,
            order_status=order_status,
            engine=engine,
            group_cols=["product_id", "product_name", "category", "selling_price", "is_active"],
            sum_cols=["total_quantity", "gross_revenue", "total_discount", "net_revenue", "order_count"])
    )

    if df.empty:
        return {"capability": "product_performance", "products": [], "by_category": []}

    df = _normalize_numeric_cols(
        df,
        [
            "selling_price",
            "total_quantity",
            "gross_revenue",
            "total_discount",
            "net_revenue",
            "order_count"])
    products = [
        {
            "product_id": r["product_id"],
            "product_name": r["product_name"],
            "category": r["category"],
            "is_active": bool(r["is_active"]),
            "selling_price": round(float(r["selling_price"]), 2),
            "total_quantity": int(r["total_quantity"]),
            "gross_revenue": round(float(r["gross_revenue"]), 2),
            "total_discount": round(float(r["total_discount"]), 2),
            "net_revenue": round(float(r["net_revenue"]), 2),
            "order_count": int(r["order_count"]),
        }
        for _, r in df.sort_values("net_revenue", ascending=False).iterrows()
    ]

    cat_df = (
        df.groupby("category", as_index=False)
        .agg(
            net_revenue=("net_revenue", "sum"),
            gross_revenue=("gross_revenue", "sum"),
            total_quantity=("total_quantity", "sum"),
            products_count=("product_id", "nunique"))
        .sort_values("net_revenue", ascending=False)
    )
    by_category = [
        {
            "category": r["category"],
            "net_revenue": round(float(r["net_revenue"]), 2),
            "gross_revenue": round(float(r["gross_revenue"]), 2),
            "total_quantity": int(r["total_quantity"]),
            "products_count": int(r["products_count"]),
        }
        for _, r in cat_df.iterrows()
    ]

    return {
        "capability": "product_performance",
        "products": products,
        "by_category": by_category,
    }


def identify_product_rankings(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    top_n: int = 10,
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None,
    products_df: Optional[pd.DataFrame] = None) -> dict[str, Any]:
    perf = analyze_product_performance(
        start_date=start_date,
        end_date=end_date,
        order_status=order_status,
        engine=engine,
        products_df=products_df)
    products = perf["products"]

    best_by_qty = sorted(products, key=lambda x: x["total_quantity"], reverse=True)[:top_n]
    highest_by_revenue = sorted(products, key=lambda x: x["net_revenue"], reverse=True)[:top_n]
    selling_products = [p for p in products if p["total_quantity"] > 0]
    low_selling = sorted(
        selling_products, key=lambda x: (x["total_quantity"], x["net_revenue"])
    )[:top_n]
    zero_sales_all = [
        p for p in products if p["total_quantity"] == 0 and p["order_count"] == 0
    ]
    active_zero_sales = [p for p in zero_sales_all if p["is_active"]]
    inactive_products = [p for p in zero_sales_all if not p["is_active"]]

    return {
        "capability": "product_rankings",
        "top_n": top_n,
        "best_selling_by_quantity": best_by_qty,
        "highest_revenue_products": highest_by_revenue,
        "low_selling_products": low_selling,
        "zero_sales_products": zero_sales_all,
        "active_zero_sales_products": active_zero_sales,
        "inactive_products": inactive_products,
    }


def analyze_sales_growth(
    current_start: Optional[date],
    current_end: Optional[date],
    previous_start: Optional[date],
    previous_end: Optional[date],
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None,
    current_orders_df: Optional[pd.DataFrame] = None,
    previous_orders_df: Optional[pd.DataFrame] = None) -> dict[str, Any]:
    curr = analyze_sales_performance(
        start_date=current_start,
        end_date=current_end,
        order_status=order_status,
        engine=engine,
        orders_df=current_orders_df)
    prev = analyze_sales_performance(
        start_date=previous_start,
        end_date=previous_end,
        order_status=order_status,
        engine=engine,
        orders_df=previous_orders_df)

    return {
        "capability": "sales_growth",
        "current_period": curr,
        "previous_period": prev,
        "growth_rates_pct": {
            "gross_revenue_growth_pct": _pct_change(
                curr["gross_revenue"], prev["gross_revenue"]
            ),
            "net_revenue_growth_pct": _pct_change(
                curr["net_revenue"], prev["net_revenue"]
            ),
            "quantity_growth_pct": _pct_change(
                curr["total_quantity_sold"], prev["total_quantity_sold"]
            ),
            "orders_growth_pct": _pct_change(curr["total_orders"], prev["total_orders"]),
        },
    }


def analyze_customer_purchases(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    top_n: int = 10,
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None,
    customers_df: Optional[pd.DataFrame] = None) -> dict[str, Any]:
    df = (
        customers_df
        if customers_df is not None
        else _load_multi_status(
            load_customer_summary,
            start_date=start_date,
            end_date=end_date,
            order_status=order_status,
            engine=engine,
            group_cols=["customer_id", "region", "customer_segment"],
            sum_cols=["order_count", "total_quantity", "gross_revenue", "total_discount", "net_revenue"])
    )

    if df.empty:
        return {
            "capability": "customer_purchases",
            "total_customers": 0,
            "active_customers": 0,
            "top_customers": [],
            "segments": [],
        }

    df = _normalize_numeric_cols(
        df,
        ["order_count", "total_quantity", "gross_revenue", "total_discount", "net_revenue"])
    df_sorted = df.sort_values("net_revenue", ascending=False)

    top_customers = [
        {
            "customer_id": r["customer_id"],
            "region": r["region"],
            "customer_segment": r["customer_segment"],
            "order_count": int(r["order_count"]),
            "total_quantity": int(r["total_quantity"]),
            "gross_revenue": round(float(r["gross_revenue"]), 2),
            "total_discount": round(float(r["total_discount"]), 2),
            "net_revenue": round(float(r["net_revenue"]), 2),
        }
        for _, r in df_sorted.head(top_n).iterrows()
    ]

    seg_series = (
        df["customer_segment"].fillna("Unknown")
        if "customer_segment" in df.columns
        else "Unknown"
    )
    seg_df = (
        df.assign(_segment=seg_series)
        .groupby("_segment", as_index=False)
        .agg(
            customers_count=("customer_id", "nunique"),
            orders_count=("order_count", "sum"),
            total_quantity=("total_quantity", "sum"),
            gross_revenue=("gross_revenue", "sum"),
            net_revenue=("net_revenue", "sum"))
        .sort_values("net_revenue", ascending=False)
    )
    segments = [
        {
            "customer_segment": r["_segment"],
            "customers_count": int(r["customers_count"]),
            "orders_count": int(r["orders_count"]),
            "total_quantity": int(r["total_quantity"]),
            "gross_revenue": round(float(r["gross_revenue"]), 2),
            "net_revenue": round(float(r["net_revenue"]), 2),
        }
        for _, r in seg_df.iterrows()
    ]

    return {
        "capability": "customer_purchases",
        "total_customers": int(df["customer_id"].nunique()),
        "active_customers": int((df["order_count"] > 0).sum()),
        "top_customers": top_customers,
        "segments": segments,
    }


def analyze_seasonality(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    engine: Optional[Engine] = None,
    daily_df: Optional[pd.DataFrame] = None) -> dict[str, Any]:
    df = (
        daily_df
        if daily_df is not None
        else _load_multi_status(
            load_daily_product_sales,
            start_date=start_date,
            end_date=end_date,
            order_status=order_status,
            engine=engine,
            group_cols=["sale_date", "product_id", "product_name", "category"],
            sum_cols=["total_quantity", "gross_revenue", "total_discount", "net_revenue", "order_count"],
            sort_cols=["sale_date", "product_id"])
    )

    if df.empty:
        return {
            "capability": "seasonality",
            "by_day_of_week": [],
            "by_month": [],
            "peak_day_of_week": None,
            "lowest_day_of_week": None,
            "peak_month": None,
            "lowest_month": None,
        }

    df = df.copy()
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    df = _normalize_numeric_cols(
        df, ["total_quantity", "gross_revenue", "total_discount", "net_revenue"]
    )

    dow_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"]
    df["day_of_week"] = df["sale_date"].dt.day_name()
    dow_df = df.groupby("day_of_week", as_index=False).agg(
        net_revenue=("net_revenue", "sum"), total_quantity=("total_quantity", "sum")
    )
    dow_df["day_of_week"] = pd.Categorical(
        dow_df["day_of_week"], categories=dow_order, ordered=True
    )
    dow_df = dow_df.sort_values("day_of_week").dropna(subset=["day_of_week"])

    by_day = [
        {
            "day_of_week": str(r["day_of_week"]),
            "net_revenue": round(float(r["net_revenue"]), 2),
            "total_quantity": int(r["total_quantity"]),
        }
        for _, r in dow_df.iterrows()
    ]

    df["month"] = df["sale_date"].dt.strftime("%Y-%m")
    month_df = (
        df.groupby("month", as_index=False)
        .agg(net_revenue=("net_revenue", "sum"), total_quantity=("total_quantity", "sum"))
        .sort_values("month")
    )
    by_month = [
        {
            "month": r["month"],
            "net_revenue": round(float(r["net_revenue"]), 2),
            "total_quantity": int(r["total_quantity"]),
        }
        for _, r in month_df.iterrows()
    ]

    return {
        "capability": "seasonality",
        "by_day_of_week": by_day,
        "by_month": by_month,
        "peak_day_of_week": max(by_day, key=lambda x: x["net_revenue"]) if by_day else None,
        "lowest_day_of_week": min(by_day, key=lambda x: x["net_revenue"]) if by_day else None,
        "peak_month": max(by_month, key=lambda x: x["net_revenue"]) if by_month else None,
        "lowest_month": min(by_month, key=lambda x: x["net_revenue"]) if by_month else None,
    }


def _next_forecast_period_and_horizon(
    hist_end: date,
    granularity: ForecastGranularity,
    explicit_period: Optional[str] = None) -> tuple[str, date, int]:
    """Derive target forecast_period label, start date, and horizon length in days."""
    next_day = hist_end + timedelta(days=1)

    if granularity == "daily":
        label = explicit_period or next_day.isoformat()
        return label, next_day, 1

    if granularity == "weekly":
        iso_year, iso_week, _ = next_day.isocalendar()
        label = explicit_period or f"{iso_year}-W{iso_week:02d}"
        return label, next_day, 7

    # monthly
    if explicit_period:
        try:
            year_s, month_s = explicit_period.strip().split("-")[:2]
            year, month = int(year_s), int(month_s)
            horizon_days = calendar.monthrange(year, month)[1]
            return f"{year:04d}-{month:02d}", date(year, month, 1), horizon_days
        except (ValueError, IndexError):
            pass

    if hist_end.month == 12:
        target_year, target_month = hist_end.year + 1, 1
    else:
        target_year, target_month = hist_end.year, hist_end.month + 1
    horizon_days = calendar.monthrange(target_year, target_month)[1]
    return f"{target_year:04d}-{target_month:02d}", date(target_year, target_month, 1), horizon_days


def _fit_simple_mean_fallback(
    daily_series: pd.Series,
    horizon_days: int,
    z_score: float,
    confidence_level: float) -> tuple[float, float, float, float]:
    """Statistical fallback using non-negative historical mean and residual std."""
    n = len(daily_series)
    y = np.maximum(0.0, daily_series.to_numpy(dtype=float))
    mu = float(y.mean()) if n > 0 else 0.0
    if not math.isfinite(mu):
        mu = 0.0

    residuals = y - mu
    sigma_res = math.sqrt(float(np.sum(residuals ** 2)) / max(1, n - 1)) if n > 1 else 0.0
    if not math.isfinite(sigma_res):
        sigma_res = 0.0

    predicted = round(max(0.0, mu * horizon_days), 2)
    sigma_h = sigma_res * math.sqrt(horizon_days * (1.0 + (horizon_days / max(1, n))))
    margin = z_score * sigma_h

    lower = round(max(0.0, predicted - margin), 2)
    upper = round(max(predicted, predicted + margin), 2)

    n_factor = min(1.0, n / 30.0)
    precision_factor = 1.0 / (1.0 + (sigma_h / max(predicted, 1.0)))
    confidence = round(
        max(0.05, min(0.99, confidence_level * (0.35 * n_factor + 0.65 * precision_factor))),
        4)
    return predicted, lower, upper, confidence


def _fit_seasonality_aware_daily_forecast(
    daily_series: pd.Series,
    forecast_start: date,
    horizon_days: int,
    z_score: float,
    confidence_level: float) -> tuple[float, float, float, float]:
    """Fit Current_Stat (t-damped linear trend + day-of-week + residual PI).

    Falls back to simple mean when series length < 7.
    Returns (predicted_demand, lower_bound, upper_bound, forecast_confidence).
    """
    n = len(daily_series)
    if n < 7:
        return _fit_simple_mean_fallback(daily_series, horizon_days, z_score, confidence_level)

    y = np.maximum(0.0, daily_series.to_numpy(dtype=float))
    t = np.arange(n, dtype=float)

    # OLS linear trend with t-stat shrinkage to avoid noisy slope over-extrapolation
    if n >= 3 and np.ptp(t) > 0:
        t_mean = float(t.mean())
        y_mean = float(y.mean())
        sxx = float(np.sum((t - t_mean) ** 2))
        slope = float(np.sum((t - t_mean) * (y - y_mean)) / sxx) if sxx > 0 else 0.0
        intercept = y_mean - slope * t_mean
        trend_resid = y - (intercept + slope * t)
        trend_se = math.sqrt(float(np.sum(trend_resid ** 2)) / max(1, n - 2))
        slope_se = trend_se / math.sqrt(sxx) if sxx > 0 else 0.0
        t_stat = abs(slope / slope_se) if slope_se > 0 else 0.0
        shrink = min(1.0, (t_stat / 1.96) ** 2) if t_stat > 0 else 0.0
        eff_slope = slope * shrink
        eff_intercept = y_mean - eff_slope * t_mean
    else:
        eff_slope = 0.0
        eff_intercept = float(y.mean()) if n > 0 else 0.0

    trend_in = eff_intercept + eff_slope * t
    detrended = y - trend_in

    # Day-of-week seasonal offsets when >= 14 days (at least 2 full weeks)
    dow_offsets: dict[int, float] = {}
    p_params = 2
    if n >= 14:
        dows = pd.to_datetime(daily_series.index).day_of_week.to_numpy()
        raw_offsets = {
            d: float(detrended[dows == d].mean()) if np.any(dows == d) else 0.0
            for d in range(7)
        }
        mean_offset = sum(raw_offsets.values()) / 7.0
        dow_offsets = {d: val - mean_offset for d, val in raw_offsets.items()}
        seasonal_in = np.array([dow_offsets[int(d)] for d in dows], dtype=float)
        p_params = 8
    else:
        seasonal_in = np.zeros(n, dtype=float)

    fitted_in = np.maximum(0.0, trend_in + seasonal_in)
    residuals = y - fitted_in
    dof = max(1, n - p_params)
    sigma_res = math.sqrt(float(np.sum(residuals ** 2)) / dof)

    # Project horizon_days forward with gentle trend damping
    future_preds = []
    for step in range(horizon_days):
        future_date = forecast_start + timedelta(days=step)
        damped_step = n + step * 0.85
        base = eff_intercept + eff_slope * damped_step
        seas = dow_offsets.get(future_date.weekday(), 0.0)
        val = max(0.0, base + seas)
        if not math.isfinite(val):
            return _fit_simple_mean_fallback(daily_series, horizon_days, z_score, confidence_level)
        future_preds.append(val)

    predicted = round(max(0.0, float(sum(future_preds))), 2)
    sigma_h = sigma_res * math.sqrt(horizon_days * (1.0 + (horizon_days / max(1, n))))
    if not (math.isfinite(predicted) and math.isfinite(sigma_h)):
        return _fit_simple_mean_fallback(daily_series, horizon_days, z_score, confidence_level)

    margin = z_score * sigma_h
    lower = round(max(0.0, predicted - margin), 2)
    upper = round(max(predicted, predicted + margin), 2)

    n_factor = min(1.0, n / 30.0)
    precision_factor = 1.0 / (1.0 + (sigma_h / max(predicted, 1.0)))
    confidence = round(
        max(0.05, min(0.99, confidence_level * (0.35 * n_factor + 0.65 * precision_factor))),
        4)
    return predicted, lower, upper, confidence


def _fit_ridge_lag_calendar_forecast(
    daily_series: pd.Series,
    forecast_start: date,
    horizon_days: int,
    z_score: float,
    confidence_level: float,
    lam: float = 10.0) -> tuple[float, float, float, float, str, Optional[str]]:
    """Optional lightweight Ridge_LagCal path for long/dense series with mandatory statistical fallback.

    Returns (predicted, lower, upper, confidence, executed_model, fallback_reason).
    """
    n = len(daily_series)
    y = np.maximum(0.0, daily_series.to_numpy(dtype=float))
    nonzero_days = int(np.sum(y > 0))
    total_qty = float(np.sum(y))

    fallback_reason: Optional[str] = None
    if n < 60:
        fallback_reason = f"series_too_short_for_ridge (n={n} < 60)"
    elif nonzero_days < 10 or (nonzero_days / max(1, n)) < 0.20 or total_qty < 15.0:
        fallback_reason = (
            f"sparse_or_intermittent_series_for_ridge "
            f"(nonzero_days={nonzero_days}/{n}, total_qty={round(total_qty, 2)})"
        )
    elif float(np.std(y)) <= 1e-9:
        fallback_reason = "zero_variance_series_for_ridge"

    if fallback_reason is not None:
        pred, lb, ub, conf = _fit_seasonality_aware_daily_forecast(
            daily_series, forecast_start, horizon_days, z_score, confidence_level
        )
        executed = "simple_mean_fallback" if n < 7 else "current_stat_fallback"
        return pred, lb, ub, conf, executed, fallback_reason

    try:
        dows = pd.to_datetime(daily_series.index).day_of_week.to_numpy()
        X_rows, Y_rows = [], []
        for t in range(7, n):
            dow_vec = [1.0 if dows[t] == d else 0.0 for d in range(6)]
            roll7 = float(y[t - 7 : t].mean())
            X_rows.append([1.0, t / max(1.0, n), y[t - 1], y[t - 7], roll7] + dow_vec)
            Y_rows.append(y[t])

        X = np.array(X_rows, dtype=float)
        Y = np.array(Y_rows, dtype=float)
        reg = lam * np.eye(X.shape[1])
        reg[0, 0] = 0.0
        w = np.linalg.solve(X.T @ X + reg, X.T @ Y)
        if not np.all(np.isfinite(w)):
            raise ValueError("Non-finite Ridge weights")

        fitted = np.maximum(0.0, X @ w)
        residuals = Y - fitted
        sigma_res = math.sqrt(float(np.sum(residuals ** 2)) / max(1, len(Y) - X.shape[1]))

        hist = list(y)
        preds = []
        max_reasonable_daily = max(10.0, float(y.max()) * 3.0)
        for step in range(horizon_days):
            fd = forecast_start + timedelta(days=step)
            dow_vec = [1.0 if fd.weekday() == d else 0.0 for d in range(6)]
            roll7 = float(np.mean(hist[-7:]))
            feat = np.array(
                [1.0, (n + step) / max(1.0, n), hist[-1], hist[-7], roll7] + dow_vec,
                dtype=float)
            yh = float(feat @ w)
            if not math.isfinite(yh) or yh > max_reasonable_daily:
                raise ValueError("Ridge rollout exceeded numerical stability guardrail")
            yh = max(0.0, yh)
            preds.append(yh)
            hist.append(yh)

        predicted = round(max(0.0, float(sum(preds))), 2)
        sigma_h = sigma_res * math.sqrt(horizon_days * (1.0 + (horizon_days / max(1, n))))
        if not (math.isfinite(predicted) and math.isfinite(sigma_h)):
            raise ValueError("Non-finite Ridge prediction interval")

        margin = z_score * sigma_h
        lower = round(max(0.0, predicted - margin), 2)
        upper = round(max(predicted, predicted + margin), 2)

        n_factor = min(1.0, n / 60.0)
        precision_factor = 1.0 / (1.0 + (sigma_h / max(predicted, 1.0)))
        confidence = round(
            max(0.05, min(0.99, confidence_level * (0.35 * n_factor + 0.65 * precision_factor))),
            4)
        return predicted, lower, upper, confidence, "ridge_lag_cal", None
    except Exception as exc:
        pred, lb, ub, conf = _fit_seasonality_aware_daily_forecast(
            daily_series, forecast_start, horizon_days, z_score, confidence_level
        )
        executed = "simple_mean_fallback" if n < 7 else "current_stat_fallback"
        return pred, lb, ub, conf, executed, f"ridge_numerical_fallback: {exc}"


def _fit_periodic_forecast(
    period_series: pd.Series,
    z_score: float,
    confidence_level: float) -> tuple[float, float, float, float]:
    """Fallback forecaster when input DataFrame is pre-aggregated at periodic (e.g. monthly) grain."""
    n = len(period_series)
    y = period_series.to_numpy(dtype=float)
    t = np.arange(n, dtype=float)

    t_mean = float(t.mean())
    y_mean = float(y.mean())
    sxx = float(np.sum((t - t_mean) ** 2))
    slope = float(np.sum((t - t_mean) * (y - y_mean)) / sxx) if sxx > 0 else 0.0
    intercept = y_mean - slope * t_mean
    fitted = np.maximum(0.0, intercept + slope * t)
    residuals = y - fitted
    sigma_res = math.sqrt(float(np.sum(residuals ** 2)) / max(1, n - 2))

    predicted = round(max(0.0, float(intercept + slope * n)), 2)
    sigma_1 = sigma_res * math.sqrt(1.0 + (1.0 / max(1, n)) + (((n - t_mean) ** 2) / sxx if sxx > 0 else 0.0))
    margin = z_score * sigma_1

    lower = round(max(0.0, predicted - margin), 2)
    upper = round(max(predicted, predicted + margin), 2)

    n_factor = min(1.0, n / 12.0)
    precision_factor = 1.0 / (1.0 + (sigma_1 / max(predicted, 1.0)))
    confidence = round(
        max(0.05, min(0.99, confidence_level * (0.35 * n_factor + 0.65 * precision_factor))),
        4)
    return predicted, lower, upper, confidence


def _allocate_group_demand(
    prod_df: pd.DataFrame,
    group_col: str,
    predicted_demand: float) -> Optional[dict[str, float]]:
    """Proportionally allocate predicted_demand across non-null group values."""
    if group_col not in prod_df.columns:
        return None
    valid = prod_df[prod_df[group_col].notna()].copy()
    valid[group_col] = valid[group_col].astype(str).str.strip()
    valid = valid[valid[group_col] != ""]
    if valid.empty:
        return None

    grouped = valid.groupby(group_col)["total_quantity"].sum()
    total_qty = float(grouped.sum())
    if total_qty <= 0:
        return None

    return {
        str(k): round(predicted_demand * (float(v) / total_qty), 2)
        for k, v in grouped.sort_values(ascending=False).items()
    }


def _resolve_granularity_from_horizon(
    forecast_granularity: Optional[ForecastGranularity],
    horizon_days: Optional[int]) -> tuple[ForecastGranularity, Optional[str]]:
    """Map explicit horizon_days to daily/weekly/monthly granularity when needed."""
    horizon_note: Optional[str] = None
    if horizon_days is not None:
        h = int(horizon_days)
        if h < 1:
            raise ValueError("horizon_days must be greater than or equal to 1.")
        if forecast_granularity is None:
            if h <= 3:
                resolved: ForecastGranularity = "daily"
            elif h <= 14:
                resolved = "weekly"
            else:
                resolved = "monthly"
            horizon_note = (
                f"Mapped horizon_days={h} to forecast_granularity='{resolved}' "
                "(ProductDemandForecast outputs single-period aggregated forecasts for "
                "daily=1d, weekly=7d, monthly=calendar-month grain)."
            )
            return resolved, horizon_note
        horizon_note = (
            f"Explicit forecast_granularity='{forecast_granularity}' applied alongside "
            f"horizon_days={h} (horizon_days did not override explicit granularity)."
        )
        return forecast_granularity, horizon_note

    resolved = forecast_granularity or "monthly"
    return resolved, None


def analyze_demand_forecast(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    forecast_granularity: Optional[ForecastGranularity] = None,
    forecast_period: Optional[str] = None,
    product_id: Optional[str] = None,
    category: Optional[str] = None,
    order_status: OrderStatusFilter = DEFAULT_ORDER_STATUSES,
    min_history_days: int = 7,
    confidence_level: float = 0.95,
    model_type: ForecastModelType = "current_stat",
    horizon_days: Optional[int] = None,
    engine: Optional[Engine] = None,
    daily_df: Optional[pd.DataFrame] = None) -> dict[str, Any]:
    """Produce structured per-product demand forecasts and statistical intervals for OR."""
    resolved_granularity, horizon_note = _resolve_granularity_from_horizon(
        forecast_granularity, horizon_days
    )
    if resolved_granularity not in {"daily", "weekly", "monthly"}:
        raise ValueError(
            f"Unsupported forecast_granularity '{resolved_granularity}'. "
            "Expected one of: 'daily', 'weekly', 'monthly'."
        )
    if model_type not in {"current_stat", "ridge_lag_cal", "auto"}:
        raise ValueError(
            f"Unsupported model_type '{model_type}'. "
            "Expected one of: 'current_stat', 'ridge_lag_cal', 'auto'."
        )
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be strictly between 0 and 1.")

    statuses = _normalize_order_statuses(order_status)
    df = (
        daily_df.copy()
        if daily_df is not None
        else _load_multi_status(
            load_product_demand_history,
            start_date=start_date,
            end_date=end_date,
            product_id=product_id,
            order_status=statuses,
            engine=engine,
            group_cols=[
                "sale_date",
                "product_id",
                "product_name",
                "category",
                "selling_price",
                "is_active",
                "region"],
            sum_cols=[
                "total_quantity",
                "gross_revenue",
                "total_discount",
                "net_revenue",
                "order_count"],
            sort_cols=["sale_date", "product_id", "region"])
    )

    if category is not None and not df.empty and "category" in df.columns:
        target_cat = category.strip().lower()
        df = df[df["category"].astype(str).str.strip().str.lower() == target_cat].copy()

    if df.empty:
        raise InsufficientHistoricalDataError(
            "Insufficient historical sales data: no records found for the requested filters."
        )

    df["sale_date"] = pd.to_datetime(df["sale_date"]).dt.date
    df = _normalize_numeric_cols(
        df,
        ["total_quantity", "gross_revenue", "total_discount", "net_revenue", "selling_price", "unit_price"])

    unique_dates = sorted(df["sale_date"].unique())
    hist_start = start_date or unique_dates[0]
    hist_end = end_date or unique_dates[-1]

    # Detect whether offline DataFrame is pre-aggregated monthly (>=25-day gaps) vs daily
    is_periodic_input = False
    if len(unique_dates) >= 3:
        gaps = [(unique_dates[i + 1] - unique_dates[i]).days for i in range(len(unique_dates) - 1)]
        if float(np.median(gaps)) >= 25.0:
            is_periodic_input = True

    span_days = (hist_end - hist_start).days + 1
    if not is_periodic_input:
        if span_days < min_history_days or len(unique_dates) < 2:
            raise InsufficientHistoricalDataError(
                f"Insufficient historical sales data: need at least {min_history_days} calendar days "
                f"and 2 distinct sale dates (got {span_days} days, {len(unique_dates)} dates)."
            )
    elif len(unique_dates) < 3:
        raise InsufficientHistoricalDataError(
            f"Insufficient periodic historical observations: need at least 3 periods (got {len(unique_dates)})."
        )

    warehouse_col = next((c for c in ("warehouse", "warehouse_id") if c in df.columns), None)
    warehouse_data_available = bool(
        warehouse_col
        and df[warehouse_col].dropna().astype(str).str.strip().ne("").any()
    )

    target_period, forecast_start, resolved_horizon_days = _next_forecast_period_and_horizon(
        hist_end=hist_end,
        granularity=resolved_granularity,
        explicit_period=forecast_period)
    z_score = float(NormalDist().inv_cdf((1.0 + confidence_level) / 2.0))
    date_index = pd.date_range(start=hist_start, end=hist_end, freq="D")

    forecasts: list[ProductDemandForecast] = []
    executed_models: set[str] = set()
    fallback_reasons: list[str] = []

    for pid, prod_df in df.groupby("product_id", sort=True):
        total_qty = float(prod_df["total_quantity"].sum())
        if product_id is not None and len(prod_df["sale_date"].unique()) < 2:
            raise InsufficientHistoricalDataError(
                f"Insufficient historical sales observations for product '{product_id}'."
            )
        if total_qty <= 0 and product_id is None:
            continue

        if is_periodic_input:
            period_series = (
                prod_df.groupby("sale_date")["total_quantity"]
                .sum()
                .sort_index()
            )
            if len(period_series) < 3:
                continue
            pred, lower, upper, conf = _fit_periodic_forecast(
                period_series=period_series,
                z_score=z_score,
                confidence_level=confidence_level)
            executed_models.add("periodic_ols_residual_interval")
        else:
            daily_grouped = prod_df.groupby("sale_date")["total_quantity"].sum()
            daily_grouped.index = pd.to_datetime(daily_grouped.index)
            daily_series = daily_grouped.reindex(date_index, fill_value=0.0)

            if model_type in {"ridge_lag_cal", "auto"}:
                pred, lower, upper, conf, exec_model, fb_reason = _fit_ridge_lag_calendar_forecast(
                    daily_series=daily_series,
                    forecast_start=forecast_start,
                    horizon_days=resolved_horizon_days,
                    z_score=z_score,
                    confidence_level=confidence_level)
                executed_models.add(exec_model)
                if fb_reason:
                    fallback_reasons.append(f"{pid}: {fb_reason}")
            else:
                if len(daily_series) < 7:
                    pred, lower, upper, conf = _fit_simple_mean_fallback(
                        daily_series=daily_series,
                        horizon_days=resolved_horizon_days,
                        z_score=z_score,
                        confidence_level=confidence_level)
                    executed_models.add("simple_mean_fallback")
                    fallback_reasons.append(
                        f"{pid}: very_short_series_simple_mean_fallback (n={len(daily_series)} < 7)"
                    )
                else:
                    pred, lower, upper, conf = _fit_seasonality_aware_daily_forecast(
                        daily_series=daily_series,
                        forecast_start=forecast_start,
                        horizon_days=resolved_horizon_days,
                        z_score=z_score,
                        confidence_level=confidence_level)
                    executed_models.add("current_stat")

        # Expected selling price: realized net unit price if available, else unit_price / catalog selling_price
        if total_qty > 0 and "net_revenue" in prod_df.columns and float(prod_df["net_revenue"].sum()) > 0:
            exp_price = round(float(prod_df["net_revenue"].sum()) / total_qty, 2)
        elif total_qty > 0 and "unit_price" in prod_df.columns:
            exp_price = round(
                float((prod_df["unit_price"] * prod_df["total_quantity"]).sum()) / total_qty,
                2)
        elif "selling_price" in prod_df.columns:
            exp_price = round(float(prod_df["selling_price"].iloc[0]), 2)
        else:
            exp_price = 0.0

        demand_by_region = _allocate_group_demand(prod_df, "region", pred)
        demand_by_warehouse = (
            _allocate_group_demand(prod_df, warehouse_col, pred)
            if warehouse_data_available and warehouse_col
            else None
        )

        forecasts.append(
            ProductDemandForecast(
                product_id=str(pid),
                product_name=(
                    str(prod_df["product_name"].iloc[0])
                    if "product_name" in prod_df.columns and pd.notna(prod_df["product_name"].iloc[0])
                    else None
                ),
                category=(
                    str(prod_df["category"].iloc[0])
                    if "category" in prod_df.columns and pd.notna(prod_df["category"].iloc[0])
                    else None
                ),
                forecast_period=target_period,
                forecast_granularity=resolved_granularity,
                predicted_demand=pred,
                forecast_lower_bound=lower,
                forecast_upper_bound=upper,
                forecast_confidence=conf,
                expected_selling_price=exp_price,
                demand_by_region=demand_by_region,
                demand_by_warehouse=demand_by_warehouse)
        )

    if not forecasts:
        raise InsufficientHistoricalDataError(
            "Insufficient per-product historical sales data to generate any product forecast."
        )

    forecasts.sort(key=lambda f: f.predicted_demand, reverse=True)

    data_gaps: list[str] = []
    if not warehouse_data_available:
        data_gaps.append(
            "demand_by_warehouse is None because sales transaction tables "
            "(sales.orders / sales.order_items) do not contain an explicit warehouse column."
        )

    if is_periodic_input:
        model_method = "periodic_ols_residual_interval"
    elif executed_models == {"ridge_lag_cal"}:
        model_method = "ridge_lag_calendar"
    elif "ridge_lag_cal" in executed_models:
        model_method = "ridge_lag_calendar_with_statistical_fallback"
    elif "current_stat_fallback" in executed_models:
        model_method = "statistical_fallback_current_stat"
    elif executed_models == {"simple_mean_fallback"}:
        model_method = "statistical_fallback_simple_mean"
    else:
        model_method = "seasonality_aware_damped_trend_residual_interval"

    assumptions = [
        f"Requested model_type='{model_type}'; executed model(s): {', '.join(sorted(executed_models))} on historical orders with order_status IN ({', '.join(statuses)}).",
        f"Prediction intervals use residual standard deviation sigma_res * sqrt(H * (1 + H / n)) at {int(confidence_level * 100)}% nominal level (z={round(z_score, 3)}).",
        "forecast_confidence combines sample adequacy and inverse relative interval width in [0.05, 0.99].",
        "expected_selling_price uses realized historical net unit price (net_revenue / total_quantity), falling back to catalog selling_price.",
        "demand_by_region allocates each product's predicted_demand using historical regional quantity shares."]
    if horizon_note:
        assumptions.append(horizon_note)
    if fallback_reasons:
        sample_reasons = "; ".join(fallback_reasons[:5])
        suffix = f" (+{len(fallback_reasons) - 5} more)" if len(fallback_reasons) > 5 else ""
        assumptions.append(f"Statistical fallback applied: {sample_reasons}{suffix}")

    result = DemandForecastResult(
        forecast_period=target_period,
        forecast_granularity=resolved_granularity,
        history_window={
            "start_date": hist_start.isoformat(),
            "end_date": hist_end.isoformat(),
        },
        interval_confidence_level=confidence_level,
        model_method=model_method,
        warehouse_data_available=warehouse_data_available,
        data_gaps=data_gaps,
        assumptions=assumptions,
        forecasts=forecasts)
    return result.model_dump()
