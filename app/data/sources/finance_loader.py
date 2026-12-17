from pathlib import Path
from typing import Optional
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.data.db import get_db_engine
from app.data.schemas.finance_schema import FinanceRecord


def load_finance_records(csv_path: Optional[Path | str] = None) -> list[FinanceRecord]:
    """Legacy CSV validator kept for backward compatibility with CSV-based tests."""
    if not csv_path:
        raise ValueError("csv_path is required when loading raw CSV FinanceRecord objects.")
    path = Path(csv_path)
    raw_df = pd.read_csv(path)
    return [FinanceRecord(**row) for row in raw_df.to_dict(orient="records")]


def load_finance_dataframe(
    csv_path: Optional[Path | str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    product_id: Optional[str] = None,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """
    Load unified daily-product financial metrics from PostgreSQL across:
    - sales.orders & sales.order_items (realized revenue & discounts)
    - finance.product_cost_history (historical COGS)
    - finance.expense_transactions (Shipping, Packaging, Operational, Other operating expenses)
    - marketing.campaign_performance (ad_spend)
    """
    if csv_path is not None:
        records = load_finance_records(csv_path)
        df = pd.DataFrame([r.model_dump() for r in records])
        for col in [
            "product_cost", "shipping_cost", "marketing_cost",
            "operational_cost", "discounts", "revenue", "budget",
        ]:
            df[col] = df[col].astype(float)
        df["date"] = pd.to_datetime(df["date"])
        if start_date:
            df = df[df["date"] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df["date"] <= pd.to_datetime(end_date)]
        if product_id:
            df = df[df["product_id"] == product_id]
        return df.reset_index(drop=True)

    db_engine = engine or get_db_engine()

    params: dict = {}
    sales_filters = ["o.order_status = 'completed'"]
    exp_filters = ["1=1"]
    mkt_filters = ["1=1"]

    if start_date:
        sales_filters.append("o.order_date::date >= :start_date")
        exp_filters.append("transaction_date >= :start_date")
        mkt_filters.append("campaign_date >= :start_date")
        params["start_date"] = start_date

    if end_date:
        sales_filters.append("o.order_date::date <= :end_date")
        exp_filters.append("transaction_date <= :end_date")
        mkt_filters.append("campaign_date <= :end_date")
        params["end_date"] = end_date

    if product_id:
        sales_filters.append("oi.product_id = :product_id")
        params["product_id"] = product_id

    sales_where = " AND ".join(sales_filters)
    exp_where = " AND ".join(exp_filters)
    mkt_where = " AND ".join(mkt_filters)

    query = text(f"""
        WITH daily_sales AS (
            SELECT
                o.order_date::date AS date,
                oi.product_id,
                p.product_name,
                p.category,
                COUNT(DISTINCT o.order_id) AS order_count,
                SUM(oi.quantity) AS units_sold,
                SUM(oi.quantity * oi.unit_price) AS gross_revenue,
                SUM(oi.discount_amount) AS discounts,
                SUM((oi.quantity * oi.unit_price) - oi.discount_amount) AS revenue,
                SUM(oi.quantity * COALESCE(pch.unit_cost, 0)) AS product_cost
            FROM sales.order_items oi
            JOIN sales.orders o ON oi.order_id = o.order_id
            JOIN shared.products p ON oi.product_id = p.product_id
            LEFT JOIN finance.product_cost_history pch
                ON oi.product_id = pch.product_id
                AND o.order_date::date >= pch.effective_from
                AND (pch.effective_to IS NULL OR o.order_date::date <= pch.effective_to)
            WHERE {sales_where}
            GROUP BY o.order_date::date, oi.product_id, p.product_name, p.category
        ),
        daily_totals AS (
            SELECT
                date,
                SUM(revenue) AS total_day_revenue,
                COUNT(*) AS active_product_rows
            FROM daily_sales
            GROUP BY date
        ),
        prod_direct_expenses AS (
            SELECT
                transaction_date AS date,
                product_id,
                SUM(CASE WHEN expense_type = 'Shipping' THEN amount ELSE 0 END) AS shipping_cost,
                SUM(CASE WHEN expense_type = 'Packaging' THEN amount ELSE 0 END) AS packaging_cost
            FROM finance.expense_transactions
            WHERE product_id IS NOT NULL AND {exp_where}
            GROUP BY transaction_date, product_id
        ),
        daily_overhead AS (
            SELECT
                transaction_date AS date,
                SUM(CASE WHEN expense_type = 'Operational' THEN amount ELSE 0 END) AS daily_operational,
                SUM(CASE WHEN expense_type = 'Other operating expenses' THEN amount ELSE 0 END) AS daily_other_op
            FROM finance.expense_transactions
            WHERE product_id IS NULL AND {exp_where}
            GROUP BY transaction_date
        ),
        daily_marketing AS (
            SELECT
                campaign_date AS date,
                SUM(ad_spend) AS daily_ad_spend
            FROM marketing.campaign_performance
            WHERE {mkt_where}
            GROUP BY campaign_date
        )
        SELECT
            ds.date,
            ds.product_id,
            ds.product_name,
            ds.category,
            ds.order_count,
            ds.units_sold,
            ROUND(ds.gross_revenue::numeric, 2) AS gross_revenue,
            ROUND(ds.discounts::numeric, 2) AS discounts,
            ROUND(ds.revenue::numeric, 2) AS revenue,
            ROUND(ds.product_cost::numeric, 2) AS product_cost,
            ROUND(COALESCE(pde.shipping_cost, 0)::numeric, 2) AS shipping_cost,
            ROUND(COALESCE(pde.packaging_cost, 0)::numeric, 2) AS packaging_cost,
            ROUND((
                COALESCE(ov.daily_operational, 0) *
                CASE WHEN dt.total_day_revenue > 0 THEN ds.revenue / dt.total_day_revenue ELSE 1.0 / GREATEST(dt.active_product_rows, 1) END
            )::numeric, 2) AS operational_cost,
            ROUND((
                COALESCE(ov.daily_other_op, 0) *
                CASE WHEN dt.total_day_revenue > 0 THEN ds.revenue / dt.total_day_revenue ELSE 1.0 / GREATEST(dt.active_product_rows, 1) END
            )::numeric, 2) AS other_operating_cost,
            ROUND((
                COALESCE(dm.daily_ad_spend, 0) *
                CASE WHEN dt.total_day_revenue > 0 THEN ds.revenue / dt.total_day_revenue ELSE 1.0 / GREATEST(dt.active_product_rows, 1) END
            )::numeric, 2) AS marketing_cost
        FROM daily_sales ds
        JOIN daily_totals dt ON ds.date = dt.date
        LEFT JOIN prod_direct_expenses pde ON ds.date = pde.date AND ds.product_id = pde.product_id
        LEFT JOIN daily_overhead ov ON ds.date = ov.date
        LEFT JOIN daily_marketing dm ON ds.date = dm.date
        ORDER BY ds.date, ds.product_id;
    """)

    with db_engine.connect() as conn:
        df = pd.read_sql(query, conn, params=params)

    if df.empty:
        return df

    float_cols = [
        "gross_revenue", "discounts", "revenue", "product_cost",
        "shipping_cost", "packaging_cost", "operational_cost",
        "other_operating_cost", "marketing_cost",
    ]
    for col in float_cols:
        df[col] = df[col].astype(float)

    df["order_count"] = df["order_count"].astype(int)
    df["units_sold"] = df["units_sold"].astype(int)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_budgets_dataframe(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    department: Optional[str] = None,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """Load departmental budgets from finance.budgets without row-level duplication."""
    db_engine = engine or get_db_engine()
    filters = ["1=1"]
    params: dict = {}

    if start_date:
        filters.append("period_end >= :start_date")
        params["start_date"] = start_date
    if end_date:
        filters.append("period_start <= :end_date")
        params["end_date"] = end_date
    if department:
        filters.append("LOWER(department) = LOWER(:department)")
        params["department"] = department

    where_clause = " AND ".join(filters)
    query = text(f"""
        SELECT budget_id, department, period_start, period_end, allocated_amount, currency
        FROM finance.budgets
        WHERE {where_clause}
        ORDER BY period_start, department;
    """)

    with db_engine.connect() as conn:
        df = pd.read_sql(query, conn, params=params)

    if not df.empty:
        df["allocated_amount"] = df["allocated_amount"].astype(float)
        df["period_start"] = pd.to_datetime(df["period_start"])
        df["period_end"] = pd.to_datetime(df["period_end"])
    return df