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
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from sqlalchemy.engine import Engine

from app.data.schemas.sales_forecast_schema import (
    DemandForecastResult,
    ForecastGranularity,
    ProductDemandForecast,
)
from app.data.schemas.sales_schema import SalesQueryFilters
from app.data.sources.sales_loader import (
    load_customer_summary,
    load_daily_product_sales,
    load_order_summary,
    load_product_demand_history,
    load_product_summary,
)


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


def _build_filters(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    product_id: Optional[str] = None,
    customer_id: Optional[str] = None,
    order_status: Optional[str] = "completed",
) -> SalesQueryFilters:
    return SalesQueryFilters(
        start_date=start_date,
        end_date=end_date,
        product_id=product_id,
        customer_id=customer_id,
        order_status=order_status,
    )


def analyze_sales_performance(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
    orders_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    filters = _build_filters(
        start_date=start_date,
        end_date=end_date,
        order_status=order_status,
    )
    df = orders_df if orders_df is not None else load_order_summary(filters, engine=engine)

    if df.empty:
        return {
            "capability": "sales_performance",
            "filters": filters.model_dump(mode="json"),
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
        "filters": filters.model_dump(mode="json"),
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
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
    daily_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    filters = _build_filters(
        start_date=start_date,
        end_date=end_date,
        order_status=order_status,
    )
    df = daily_df if daily_df is not None else load_daily_product_sales(filters, engine=engine)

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
            quantity_sold=("total_quantity", "sum"),
        )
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
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
    products_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    filters = _build_filters(
        start_date=start_date,
        end_date=end_date,
        order_status=order_status,
    )
    df = products_df if products_df is not None else load_product_summary(filters, engine=engine)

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
            "order_count",
        ],
    )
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
            products_count=("product_id", "nunique"),
        )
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
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
    products_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    perf = analyze_product_performance(
        start_date=start_date,
        end_date=end_date,
        order_status=order_status,
        engine=engine,
        products_df=products_df,
    )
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
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
    current_orders_df: Optional[pd.DataFrame] = None,
    previous_orders_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    curr = analyze_sales_performance(
        start_date=current_start,
        end_date=current_end,
        order_status=order_status,
        engine=engine,
        orders_df=current_orders_df,
    )
    prev = analyze_sales_performance(
        start_date=previous_start,
        end_date=previous_end,
        order_status=order_status,
        engine=engine,
        orders_df=previous_orders_df,
    )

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
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
    customers_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    filters = _build_filters(
        start_date=start_date,
        end_date=end_date,
        order_status=order_status,
    )
    df = customers_df if customers_df is not None else load_customer_summary(filters, engine=engine)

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
        ["order_count", "total_quantity", "gross_revenue", "total_discount", "net_revenue"],
    )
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
            net_revenue=("net_revenue", "sum"),
        )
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
    order_status: Optional[str] = "completed",
    engine: Optional[Engine] = None,
    daily_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    filters = _build_filters(
        start_date=start_date,
        end_date=end_date,
        order_status=order_status,
    )
    df = daily_df if daily_df is not None else load_daily_product_sales(filters, engine=engine)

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
        "Sunday",
    ]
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
    explicit_period: Optional[str] = None,
) -> tuple[str, date, int]:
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


def _fit_seasonality_aware_daily_forecast(
    daily_series: pd.Series,
    forecast_start: date,
    horizon_days: int,
    z_score: float,
    confidence_level: float,
) -> tuple[float, float, float, float]:
    """Fit trend-damped + day-of-week model and compute residual-based prediction interval.

    Returns (predicted_demand, lower_bound, upper_bound, forecast_confidence).
    """
    n = len(daily_series)
    y = daily_series.to_numpy(dtype=float)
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
        future_preds.append(max(0.0, base + seas))

    predicted = round(float(sum(future_preds)), 2)
    sigma_h = sigma_res * math.sqrt(horizon_days * (1.0 + (horizon_days / max(1, n))))
    margin = z_score * sigma_h

    lower = round(max(0.0, predicted - margin), 2)
    upper = round(max(predicted, predicted + margin), 2)

    n_factor = min(1.0, n / 30.0)
    precision_factor = 1.0 / (1.0 + (sigma_h / max(predicted, 1.0)))
    confidence = round(
        max(0.05, min(0.99, confidence_level * (0.35 * n_factor + 0.65 * precision_factor))),
        4,
    )
    return predicted, lower, upper, confidence


def _fit_periodic_forecast(
    period_series: pd.Series,
    z_score: float,
    confidence_level: float,
) -> tuple[float, float, float, float]:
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
        4,
    )
    return predicted, lower, upper, confidence


def _allocate_group_demand(
    prod_df: pd.DataFrame,
    group_col: str,
    predicted_demand: float,
) -> Optional[dict[str, float]]:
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


def analyze_demand_forecast(
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    forecast_granularity: ForecastGranularity = "monthly",
    forecast_period: Optional[str] = None,
    product_id: Optional[str] = None,
    order_status: Optional[str] = "completed",
    min_history_days: int = 7,
    confidence_level: float = 0.95,
    engine: Optional[Engine] = None,
    daily_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Produce structured per-product demand forecasts and statistical intervals for OR."""
    if forecast_granularity not in {"daily", "weekly", "monthly"}:
        raise ValueError(
            f"Unsupported forecast_granularity '{forecast_granularity}'. "
            "Expected one of: 'daily', 'weekly', 'monthly'."
        )
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be strictly between 0 and 1.")

    filters = _build_filters(
        start_date=start_date,
        end_date=end_date,
        product_id=product_id,
        order_status=order_status,
    )
    df = daily_df.copy() if daily_df is not None else load_product_demand_history(filters, engine=engine)

    if df.empty:
        raise InsufficientHistoricalDataError(
            "Insufficient historical sales data: no records found for the requested period."
        )

    df["sale_date"] = pd.to_datetime(df["sale_date"]).dt.date
    df = _normalize_numeric_cols(
        df,
        ["total_quantity", "gross_revenue", "total_discount", "net_revenue", "selling_price", "unit_price"],
    )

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

    target_period, forecast_start, horizon_days = _next_forecast_period_and_horizon(
        hist_end=hist_end,
        granularity=forecast_granularity,
        explicit_period=forecast_period,
    )
    z_score = float(NormalDist().inv_cdf((1.0 + confidence_level) / 2.0))
    date_index = pd.date_range(start=hist_start, end=hist_end, freq="D")

    forecasts: list[ProductDemandForecast] = []
    for pid, prod_df in df.groupby("product_id", sort=True):
        # Skip explicitly inactive products if column is provided and total_quantity is 0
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
                confidence_level=confidence_level,
            )
        else:
            daily_grouped = prod_df.groupby("sale_date")["total_quantity"].sum()
            daily_grouped.index = pd.to_datetime(daily_grouped.index)
            daily_series = daily_grouped.reindex(date_index, fill_value=0.0)
            pred, lower, upper, conf = _fit_seasonality_aware_daily_forecast(
                daily_series=daily_series,
                forecast_start=forecast_start,
                horizon_days=horizon_days,
                z_score=z_score,
                confidence_level=confidence_level,
            )

        # Expected selling price: realized net unit price if available, else unit_price / catalog selling_price
        if total_qty > 0 and "net_revenue" in prod_df.columns and float(prod_df["net_revenue"].sum()) > 0:
            exp_price = round(float(prod_df["net_revenue"].sum()) / total_qty, 2)
        elif total_qty > 0 and "unit_price" in prod_df.columns:
            exp_price = round(
                float((prod_df["unit_price"] * prod_df["total_quantity"]).sum()) / total_qty,
                2,
            )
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
                forecast_granularity=forecast_granularity,
                predicted_demand=pred,
                forecast_lower_bound=lower,
                forecast_upper_bound=upper,
                forecast_confidence=conf,
                expected_selling_price=exp_price,
                demand_by_region=demand_by_region,
                demand_by_warehouse=demand_by_warehouse,
            )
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

    assumptions = [
        f"Forecasts use { 'periodic trend regression' if is_periodic_input else 't-damped linear trend + day-of-week seasonality regression' } on historical {order_status or 'all'} orders.",
        f"Prediction intervals use residual standard deviation sigma_res * sqrt(H * (1 + H / n)) at {int(confidence_level * 100)}% nominal level (z={round(z_score, 3)}).",
        "forecast_confidence combines sample adequacy and inverse relative interval width in [0.05, 0.99].",
        "expected_selling_price uses realized historical net unit price (net_revenue / total_quantity), falling back to catalog selling_price.",
        "demand_by_region allocates each product's predicted_demand using historical regional quantity shares.",
    ]

    result = DemandForecastResult(
        forecast_period=target_period,
        forecast_granularity=forecast_granularity,
        history_window={
            "start_date": hist_start.isoformat(),
            "end_date": hist_end.isoformat(),
        },
        interval_confidence_level=confidence_level,
        model_method=(
            "periodic_ols_residual_interval"
            if is_periodic_input
            else "seasonality_aware_damped_trend_residual_interval"
        ),
        warehouse_data_available=warehouse_data_available,
        data_gaps=data_gaps,
        assumptions=assumptions,
        forecasts=forecasts,
    )
    return result.model_dump()
