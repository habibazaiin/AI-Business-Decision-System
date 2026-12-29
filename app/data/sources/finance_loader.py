from pathlib import Path
from typing import Any, Literal, Optional
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.data.db import get_db_engine
from app.data.schemas.finance_schema import FinanceRecord

UNALLOCATED_OVERHEAD_PRODUCT_ID = "__UNALLOCATED_OVERHEAD__"

AllocationMethod = Literal["revenue", "units", "orders", "equal"]

_ALLOCATION_WEIGHT_SQL: dict[str, str] = {
    "revenue": (
        "CASE WHEN dt.total_day_revenue > 0 THEN pdb.revenue / dt.total_day_revenue "
        "ELSE 1.0 / GREATEST(dt.active_product_rows, 1) END"
    ),
    "units": (
        "CASE WHEN dt.total_day_units > 0 THEN pdb.units_sold::double precision / dt.total_day_units "
        "ELSE 1.0 / GREATEST(dt.active_product_rows, 1) END"
    ),
    "orders": (
        "CASE WHEN dt.total_day_orders > 0 THEN pdb.order_count::double precision / dt.total_day_orders "
        "ELSE 1.0 / GREATEST(dt.active_product_rows, 1) END"
    ),
    "equal": "1.0 / GREATEST(dt.active_product_rows, 1)",
}


def load_finance_records(csv_path: Optional[Path | str] = None) -> list[FinanceRecord]:
    """CSV validator supporting both minimal 10-column and extended finance CSV files."""
    if not csv_path:
        raise ValueError("csv_path is required when loading raw CSV FinanceRecord objects.")
    path = Path(csv_path)
    raw_df = pd.read_csv(path)
    if raw_df.empty:
        return []
    clean_records = raw_df.where(pd.notna(raw_df), None).to_dict(orient="records")
    return [FinanceRecord(**row) for row in clean_records]


def fetch_table_date_coverage(engine: Optional[Engine] = None) -> dict[str, dict[str, Optional[str]]]:
    """
    Query actual MIN/MAX date bounds independently for every source table so data_coverage
    verifies real table completeness (sales, expenses, marketing, budgets, purchase_orders).
    """
    db_engine = engine or get_db_engine()
    query = text("""
        SELECT 'sales' AS source_table,
               MIN(order_date::date)::text AS min_date,
               MAX(order_date::date)::text AS max_date
        FROM sales.orders
        WHERE LOWER(TRIM(COALESCE(order_status, ''))) IN ('completed', 'delivered')
        UNION ALL
        SELECT 'expenses' AS source_table,
               MIN(transaction_date::date)::text AS min_date,
               MAX(transaction_date::date)::text AS max_date
        FROM finance.expense_transactions
        UNION ALL
        SELECT 'marketing' AS source_table,
               MIN(campaign_date::date)::text AS min_date,
               MAX(campaign_date::date)::text AS max_date
        FROM marketing.campaign_performance
        UNION ALL
        SELECT 'budgets' AS source_table,
               MIN(period_start::date)::text AS min_date,
               MAX(period_end::date)::text AS max_date
        FROM finance.budgets
        UNION ALL
        SELECT 'purchase_orders' AS source_table,
               MIN(order_date::date)::text AS min_date,
               MAX(order_date::date)::text AS max_date
        FROM inventory.purchase_orders
        WHERE LOWER(TRIM(COALESCE(status, ''))) NOT IN ('cancelled', 'canceled');
    """)
    with db_engine.connect() as conn:
        rows = conn.execute(query).mappings().all()

    return {
        str(row["source_table"]): {
            "min_date": row["min_date"],
            "max_date": row["max_date"],
        }
        for row in rows
    }


def load_finance_dataframe(
    csv_path: Optional[Path | str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    product_id: Optional[str] = None,
    allocation_method: AllocationMethod = "revenue",
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """
    Load unified daily-product financial metrics from PostgreSQL across:
      - sales.orders & sales.order_items (completed orders: realized revenue & discounts)
      - finance.product_cost_history (single-match LATERAL historical COGS + missing-cost tracking)
      - finance.expense_transactions (ALL expense types, both product-linked and company-wide)
      - marketing.campaign_performance (ad_spend)

    Accounting guarantees:
      - Every expense transaction is counted EXACTLY ONCE.
      - Full floating precision is preserved during SQL allocation.
      - Prevents double-counting from overlapping cost history via LATERAL LIMIT 1.
      - Flags product_ids missing from shared.products via `has_unknown_product`.
      - Preserves zero-sales expense/marketing days via `__UNALLOCATED_OVERHEAD__`.
    """
    if allocation_method not in _ALLOCATION_WEIGHT_SQL:
        raise ValueError(
            f"Unsupported allocation_method '{allocation_method}'. "
            f"Choose one of: {list(_ALLOCATION_WEIGHT_SQL)}"
        )

    if csv_path is not None:
        records = load_finance_records(csv_path)
        if not records:
            empty_df = pd.DataFrame()
            empty_df.attrs["source"] = "csv"
            empty_df.attrs["has_sql_refund_tax"] = True
            empty_df.attrs["allocation_method"] = "direct_csv"
            return empty_df

        df = pd.DataFrame([r.model_dump() for r in records])

        float_cols = [
            "product_cost",
            "shipping_cost",
            "packaging_cost",
            "marketing_cost",
            "operational_cost",
            "other_operating_cost",
            "discounts",
            "refunds",
            "tax_amount",
            "gross_revenue",
            "budget",
        ]
        for col in float_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)

        # Preserve true signed Net Revenue (never clip negative refund days to zero)
        df["revenue"] = (
            df["gross_revenue"] - df["discounts"] - df["refunds"]
        ).astype(float)
        df["unclassified_expense_cost"] = 0.0
        df["has_unknown_product"] = False

        if "units_sold" in df.columns and df["units_sold"].isna().all():
            df = df.drop(columns=["units_sold"])

        df["date"] = pd.to_datetime(df["date"])
        if start_date:
            df = df[df["date"] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df["date"] <= pd.to_datetime(end_date)]
        if product_id:
            df = df[df["product_id"] == product_id]
        df = df.reset_index(drop=True)
        df.attrs["source"] = "csv"
        df.attrs["has_sql_refund_tax"] = True
        df.attrs["allocation_method"] = "direct_csv"
        return df

    db_engine = engine or get_db_engine()
    weight_sql = _ALLOCATION_WEIGHT_SQL[allocation_method]

    params: dict[str, Any] = {}
    day_sales_filters = ["LOWER(TRIM(COALESCE(o.order_status, ''))) IN ('completed', 'delivered')"]
    sales_filters = ["LOWER(TRIM(COALESCE(o.order_status, ''))) IN ('completed', 'delivered')"]
    prod_exp_filters = ["et.product_id IS NOT NULL"]
    shared_exp_filters = ["product_id IS NULL"]
    mkt_filters = ["1=1"]

    if start_date:
        day_sales_filters.append("o.order_date::date >= :start_date")
        sales_filters.append("o.order_date::date >= :start_date")
        prod_exp_filters.append("et.transaction_date::date >= :start_date")
        shared_exp_filters.append("transaction_date::date >= :start_date")
        mkt_filters.append("campaign_date::date >= :start_date")
        params["start_date"] = start_date

    if end_date:
        day_sales_filters.append("o.order_date::date <= :end_date")
        sales_filters.append("o.order_date::date <= :end_date")
        prod_exp_filters.append("et.transaction_date::date <= :end_date")
        shared_exp_filters.append("transaction_date::date <= :end_date")
        mkt_filters.append("campaign_date::date <= :end_date")
        params["end_date"] = end_date

    if product_id:
        sales_filters.append("oi.product_id = :product_id")
        prod_exp_filters.append("et.product_id = :product_id")
        params["product_id"] = product_id

    day_sales_where = " AND ".join(day_sales_filters)
    sales_where = " AND ".join(sales_filters)
    prod_exp_where = " AND ".join(prod_exp_filters)
    shared_exp_where = " AND ".join(shared_exp_filters)
    mkt_where = " AND ".join(mkt_filters)

    zero_sales_union_sql = ""
    if not product_id:
        zero_sales_union_sql = f"""
        UNION ALL
        SELECT
            z.date,
            '{UNALLOCATED_OVERHEAD_PRODUCT_ID}'::text AS product_id,
            'Unallocated Overhead & Marketing'::text AS product_name,
            'Overhead'::text AS category,
            FALSE AS has_unknown_product,
            0::bigint AS order_count,
            0::bigint AS units_sold,
            0.0::double precision AS gross_revenue,
            0.0::double precision AS discounts,
            0.0::double precision AS refunds,
            0.0::double precision AS tax_amount,
            0.0::double precision AS revenue,
            0.0::double precision AS product_cost,
            0::bigint AS missing_cost_units,
            FALSE AS has_missing_cost,
            COALESCE(sh.shared_shipping, 0)::double precision AS shipping_cost,
            COALESCE(sh.shared_packaging, 0)::double precision AS packaging_cost,
            COALESCE(sh.shared_operational, 0)::double precision AS operational_cost,
            (COALESCE(sh.shared_other_op, 0) + COALESCE(sh.shared_unclassified, 0))::double precision AS other_operating_cost,
            COALESCE(sh.shared_unclassified, 0)::double precision AS unclassified_expense_cost,
            COALESCE(dm.daily_ad_spend, 0)::double precision AS marketing_cost
        FROM (
            SELECT date FROM daily_shared_expenses
            UNION
            SELECT date FROM daily_marketing
        ) z
        LEFT JOIN daily_totals dt ON z.date = dt.date
        LEFT JOIN daily_shared_expenses sh ON z.date = sh.date
        LEFT JOIN daily_marketing dm ON z.date = dm.date
        WHERE dt.date IS NULL
          AND (
              COALESCE(sh.shared_shipping, 0) <> 0
              OR COALESCE(sh.shared_packaging, 0) <> 0
              OR COALESCE(sh.shared_operational, 0) <> 0
              OR COALESCE(sh.shared_other_op, 0) <> 0
              OR COALESCE(sh.shared_unclassified, 0) <> 0
              OR COALESCE(dm.daily_ad_spend, 0) <> 0
          )
        """

    query = text(f"""
        WITH daily_sales AS (
            SELECT
                o.order_date::date AS date,
                oi.product_id,
                COALESCE(p.product_name, 'UNKNOWN_PRODUCT') AS product_name,
                COALESCE(p.category, 'Unknown') AS category,
                BOOL_OR(p.product_id IS NULL) AS has_unknown_product,
                COUNT(DISTINCT o.order_id) AS order_count,
                SUM(oi.quantity) AS units_sold,
                SUM(oi.quantity * oi.unit_price)::double precision AS gross_revenue,
                SUM(COALESCE(oi.discount_amount, 0))::double precision AS discounts,
                SUM((oi.quantity * oi.unit_price) - COALESCE(oi.discount_amount, 0))::double precision AS revenue,
                SUM(oi.quantity * COALESCE(pch.unit_cost, 0))::double precision AS product_cost,
                SUM(CASE WHEN pch.unit_cost IS NULL THEN oi.quantity ELSE 0 END) AS missing_cost_units,
                BOOL_OR(pch.unit_cost IS NULL) AS has_missing_cost
            FROM sales.order_items oi
            JOIN sales.orders o ON oi.order_id = o.order_id
            LEFT JOIN shared.products p ON oi.product_id = p.product_id
            LEFT JOIN LATERAL (
                SELECT c.unit_cost
                FROM finance.product_cost_history c
                WHERE c.product_id = oi.product_id
                  AND o.order_date::date >= c.effective_from
                  AND (c.effective_to IS NULL OR o.order_date::date <= c.effective_to)
                ORDER BY c.effective_from DESC, c.effective_to DESC NULLS FIRST
                LIMIT 1
            ) pch ON TRUE
            WHERE {sales_where}
            GROUP BY o.order_date::date, oi.product_id, COALESCE(p.product_name, 'UNKNOWN_PRODUCT'), COALESCE(p.category, 'Unknown')
        ),
        daily_totals AS (
            SELECT
                o.order_date::date AS date,
                SUM((oi.quantity * oi.unit_price) - COALESCE(oi.discount_amount, 0))::double precision AS total_day_revenue,
                SUM(oi.quantity)::double precision AS total_day_units,
                COUNT(DISTINCT o.order_id)::double precision AS total_day_orders,
                COUNT(DISTINCT oi.product_id) AS active_product_rows
            FROM sales.order_items oi
            JOIN sales.orders o ON oi.order_id = o.order_id
            WHERE {day_sales_where}
            GROUP BY o.order_date::date
        ),
        prod_direct_expenses AS (
            SELECT
                et.transaction_date::date AS date,
                et.product_id,
                COALESCE(p.product_name, 'UNKNOWN_PRODUCT') AS product_name,
                COALESCE(p.category, 'Unknown') AS category,
                BOOL_OR(p.product_id IS NULL) AS has_unknown_product,
                SUM(CASE WHEN LOWER(TRIM(COALESCE(et.expense_type, ''))) = 'shipping' THEN et.amount ELSE 0 END)::double precision AS direct_shipping,
                SUM(CASE WHEN LOWER(TRIM(COALESCE(et.expense_type, ''))) = 'packaging' THEN et.amount ELSE 0 END)::double precision AS direct_packaging,
                SUM(CASE WHEN LOWER(TRIM(COALESCE(et.expense_type, ''))) = 'operational' THEN et.amount ELSE 0 END)::double precision AS direct_operational,
                SUM(CASE WHEN LOWER(TRIM(COALESCE(et.expense_type, ''))) = 'other operating expenses' THEN et.amount ELSE 0 END)::double precision AS direct_other_op,
                SUM(CASE WHEN LOWER(TRIM(COALESCE(et.expense_type, ''))) NOT IN ('shipping', 'packaging', 'operational', 'other operating expenses') THEN et.amount ELSE 0 END)::double precision AS direct_unclassified
            FROM finance.expense_transactions et
            LEFT JOIN shared.products p ON et.product_id = p.product_id
            WHERE {prod_exp_where}
            GROUP BY et.transaction_date::date, et.product_id, COALESCE(p.product_name, 'UNKNOWN_PRODUCT'), COALESCE(p.category, 'Unknown')
        ),
        daily_shared_expenses AS (
            SELECT
                transaction_date::date AS date,
                SUM(CASE WHEN LOWER(TRIM(COALESCE(expense_type, ''))) = 'shipping' THEN amount ELSE 0 END)::double precision AS shared_shipping,
                SUM(CASE WHEN LOWER(TRIM(COALESCE(expense_type, ''))) = 'packaging' THEN amount ELSE 0 END)::double precision AS shared_packaging,
                SUM(CASE WHEN LOWER(TRIM(COALESCE(expense_type, ''))) = 'operational' THEN amount ELSE 0 END)::double precision AS shared_operational,
                SUM(CASE WHEN LOWER(TRIM(COALESCE(expense_type, ''))) = 'other operating expenses' THEN amount ELSE 0 END)::double precision AS shared_other_op,
                SUM(CASE WHEN LOWER(TRIM(COALESCE(expense_type, ''))) NOT IN ('shipping', 'packaging', 'operational', 'other operating expenses') THEN amount ELSE 0 END)::double precision AS shared_unclassified
            FROM finance.expense_transactions
            WHERE {shared_exp_where}
            GROUP BY transaction_date::date
        ),
        daily_marketing AS (
            SELECT
                campaign_date::date AS date,
                SUM(ad_spend)::double precision AS daily_ad_spend
            FROM marketing.campaign_performance
            WHERE {mkt_where}
            GROUP BY campaign_date::date
        ),
        product_daily_base AS (
            SELECT
                COALESCE(ds.date, pde.date) AS date,
                COALESCE(ds.product_id, pde.product_id) AS product_id,
                COALESCE(ds.product_name, pde.product_name, 'UNKNOWN_PRODUCT') AS product_name,
                COALESCE(ds.category, pde.category, 'Unknown') AS category,
                (COALESCE(ds.has_unknown_product, FALSE) OR COALESCE(pde.has_unknown_product, FALSE)) AS has_unknown_product,
                (ds.date IS NOT NULL) AS has_sales,
                COALESCE(ds.order_count, 0) AS order_count,
                COALESCE(ds.units_sold, 0) AS units_sold,
                COALESCE(ds.gross_revenue, 0.0) AS gross_revenue,
                COALESCE(ds.discounts, 0.0) AS discounts,
                COALESCE(ds.revenue, 0.0) AS revenue,
                COALESCE(ds.product_cost, 0.0) AS product_cost,
                COALESCE(ds.missing_cost_units, 0) AS missing_cost_units,
                COALESCE(ds.has_missing_cost, FALSE) AS has_missing_cost,
                COALESCE(pde.direct_shipping, 0.0) AS direct_shipping,
                COALESCE(pde.direct_packaging, 0.0) AS direct_packaging,
                COALESCE(pde.direct_operational, 0.0) AS direct_operational,
                COALESCE(pde.direct_other_op, 0.0) AS direct_other_op,
                COALESCE(pde.direct_unclassified, 0.0) AS direct_unclassified
            FROM daily_sales ds
            FULL OUTER JOIN prod_direct_expenses pde
                ON ds.date = pde.date AND ds.product_id = pde.product_id
        ),
        combined AS (
            SELECT
                pdb.date,
                pdb.product_id::text AS product_id,
                pdb.product_name::text AS product_name,
                pdb.category::text AS category,
                pdb.has_unknown_product,
                pdb.order_count::bigint AS order_count,
                pdb.units_sold::bigint AS units_sold,
                pdb.gross_revenue::double precision AS gross_revenue,
                pdb.discounts::double precision AS discounts,
                0.0::double precision AS refunds,
                0.0::double precision AS tax_amount,
                pdb.revenue::double precision AS revenue,
                pdb.product_cost::double precision AS product_cost,
                pdb.missing_cost_units::bigint AS missing_cost_units,
                pdb.has_missing_cost,
                (
                    pdb.direct_shipping +
                    CASE WHEN pdb.has_sales AND dt.date IS NOT NULL
                        THEN COALESCE(sh.shared_shipping, 0.0) * ({weight_sql})
                        ELSE 0.0
                    END
                )::double precision AS shipping_cost,
                (
                    pdb.direct_packaging +
                    CASE WHEN pdb.has_sales AND dt.date IS NOT NULL
                        THEN COALESCE(sh.shared_packaging, 0.0) * ({weight_sql})
                        ELSE 0.0
                    END
                )::double precision AS packaging_cost,
                (
                    pdb.direct_operational +
                    CASE WHEN pdb.has_sales AND dt.date IS NOT NULL
                        THEN COALESCE(sh.shared_operational, 0.0) * ({weight_sql})
                        ELSE 0.0
                    END
                )::double precision AS operational_cost,
                (
                    pdb.direct_other_op + pdb.direct_unclassified +
                    CASE WHEN pdb.has_sales AND dt.date IS NOT NULL
                        THEN (COALESCE(sh.shared_other_op, 0.0) + COALESCE(sh.shared_unclassified, 0.0)) * ({weight_sql})
                        ELSE 0.0
                    END
                )::double precision AS other_operating_cost,
                (
                    pdb.direct_unclassified +
                    CASE WHEN pdb.has_sales AND dt.date IS NOT NULL
                        THEN COALESCE(sh.shared_unclassified, 0.0) * ({weight_sql})
                        ELSE 0.0
                    END
                )::double precision AS unclassified_expense_cost,
                (
                    CASE WHEN pdb.has_sales AND dt.date IS NOT NULL
                        THEN COALESCE(dm.daily_ad_spend, 0.0) * ({weight_sql})
                        ELSE 0.0
                    END
                )::double precision AS marketing_cost
            FROM product_daily_base pdb
            LEFT JOIN daily_totals dt ON pdb.date = dt.date
            LEFT JOIN daily_shared_expenses sh ON pdb.date = sh.date
            LEFT JOIN daily_marketing dm ON pdb.date = dm.date
            {zero_sales_union_sql}
        )
        SELECT *
        FROM combined
        ORDER BY date, product_id;
    """)

    with db_engine.connect() as conn:
        df = pd.read_sql(query, conn, params=params)

    if df.empty:
        df.attrs["source"] = "database"
        df.attrs["has_sql_refund_tax"] = False
        df.attrs["allocation_method"] = allocation_method
        return df

    float_cols = [
        "gross_revenue",
        "discounts",
        "refunds",
        "tax_amount",
        "revenue",
        "product_cost",
        "shipping_cost",
        "packaging_cost",
        "operational_cost",
        "other_operating_cost",
        "unclassified_expense_cost",
        "marketing_cost",
    ]
    for col in float_cols:
        df[col] = df[col].astype(float)

    df["order_count"] = df["order_count"].astype(int)
    df["units_sold"] = df["units_sold"].astype(int)
    df["missing_cost_units"] = df["missing_cost_units"].astype(int)
    df["has_missing_cost"] = df["has_missing_cost"].astype(bool)
    df["has_unknown_product"] = df["has_unknown_product"].astype(bool)
    df["date"] = pd.to_datetime(df["date"])
    df.attrs["source"] = "database"
    df.attrs["has_sql_refund_tax"] = False
    df.attrs["allocation_method"] = allocation_method
    return df


def load_budgets_dataframe(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    department: Optional[str] = None,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """Load overlapping departmental budgets from finance.budgets without row-level duplication."""
    db_engine = engine or get_db_engine()
    filters = ["1=1"]
    params: dict[str, Any] = {}

    if start_date:
        filters.append("period_end::date >= :start_date")
        params["start_date"] = start_date
    if end_date:
        filters.append("period_start::date <= :end_date")
        params["end_date"] = end_date
    if department:
        filters.append("LOWER(TRIM(department)) = LOWER(TRIM(:department))")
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


def fetch_inventory_valuation_snapshot(
    as_of_date: Optional[str] = None,
    product_id: Optional[str] = None,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """Fetch latest inventory stock levels joined with product catalog and LATERAL unit cost."""
    db_engine = engine or get_db_engine()
    params: dict[str, Any] = {}
    date_subquery_filter = ""
    if as_of_date:
        date_subquery_filter = "WHERE snapshot_date::date <= :as_of_date"
        params["as_of_date"] = as_of_date

    prod_filter = ""
    if product_id:
        prod_filter = "AND s.product_id = :product_id"
        params["product_id"] = product_id

    query = text(f"""
        SELECT
            s.snapshot_id,
            s.snapshot_date,
            s.product_id,
            COALESCE(p.product_name, 'UNKNOWN_PRODUCT') AS product_name,
            COALESCE(p.category, 'Unknown') AS category,
            s.warehouse_id,
            COALESCE(s.on_hand_quantity, 0) AS on_hand_quantity,
            COALESCE(s.reserved_quantity, 0) AS reserved_quantity,
            COALESCE(pch.unit_cost, 0)::double precision AS unit_cost,
            (pch.unit_cost IS NULL) AS has_missing_cost,
            (COALESCE(s.on_hand_quantity, 0) * COALESCE(pch.unit_cost, 0))::double precision AS inventory_capital_egp
        FROM inventory.inventory_snapshots s
        LEFT JOIN shared.products p ON s.product_id = p.product_id
        LEFT JOIN LATERAL (
            SELECT c.unit_cost
            FROM finance.product_cost_history c
            WHERE c.product_id = s.product_id
              AND s.snapshot_date::date >= c.effective_from
              AND (c.effective_to IS NULL OR s.snapshot_date::date <= c.effective_to)
            ORDER BY c.effective_from DESC, c.effective_to DESC NULLS FIRST
            LIMIT 1
        ) pch ON TRUE
        WHERE s.snapshot_date = (
            SELECT MAX(snapshot_date)
            FROM inventory.inventory_snapshots
            {date_subquery_filter}
        )
        {prod_filter}
        ORDER BY s.product_id, s.warehouse_id;
    """)
    with db_engine.connect() as conn:
        df = pd.read_sql(query, conn, params=params)

    if not df.empty:
        df["on_hand_quantity"] = df["on_hand_quantity"].astype(int)
        df["reserved_quantity"] = df["reserved_quantity"].astype(int)
        df["unit_cost"] = df["unit_cost"].astype(float)
        df["has_missing_cost"] = df["has_missing_cost"].astype(bool)
        df["inventory_capital_egp"] = df["inventory_capital_egp"].astype(float)
    return df


def fetch_purchase_orders_summary(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    product_id: Optional[str] = None,
    exclude_cancelled: bool = True,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """Fetch supplier purchase order items joined with order headers and products."""
    db_engine = engine or get_db_engine()
    filters = ["1=1"]
    params: dict[str, Any] = {}

    if exclude_cancelled:
        filters.append("LOWER(TRIM(COALESCE(po.status, ''))) NOT IN ('cancelled', 'canceled')")
    if start_date:
        filters.append("po.order_date::date >= :start_date")
        params["start_date"] = start_date
    if end_date:
        filters.append("po.order_date::date <= :end_date")
        params["end_date"] = end_date
    if product_id:
        filters.append("poi.product_id = :product_id")
        params["product_id"] = product_id

    query = text(f"""
        SELECT
            po.purchase_order_id,
            po.supplier_id,
            po.order_date,
            po.expected_arrival_date,
            po.status,
            poi.po_item_id,
            poi.product_id,
            COALESCE(p.product_name, 'UNKNOWN_PRODUCT') AS product_name,
            COALESCE(p.category, 'Unknown') AS category,
            poi.warehouse_id,
            COALESCE(poi.ordered_quantity, 0) AS ordered_quantity,
            COALESCE(poi.received_quantity, 0) AS received_quantity,
            COALESCE(poi.unit_cost, 0)::double precision AS unit_cost,
            (COALESCE(poi.ordered_quantity, 0) * COALESCE(poi.unit_cost, 0))::double precision AS po_ordered_cost_egp,
            (COALESCE(poi.received_quantity, 0) * COALESCE(poi.unit_cost, 0))::double precision AS po_received_cost_egp
        FROM inventory.purchase_order_items poi
        JOIN inventory.purchase_orders po ON poi.purchase_order_id = po.purchase_order_id
        LEFT JOIN shared.products p ON poi.product_id = p.product_id
        WHERE {" AND ".join(filters)}
        ORDER BY po.order_date, po.purchase_order_id;
    """)
    with db_engine.connect() as conn:
        df = pd.read_sql(query, conn, params=params)

    if not df.empty:
        df["ordered_quantity"] = df["ordered_quantity"].astype(int)
        df["received_quantity"] = df["received_quantity"].astype(int)
        df["unit_cost"] = df["unit_cost"].astype(float)
        df["po_ordered_cost_egp"] = df["po_ordered_cost_egp"].astype(float)
        df["po_received_cost_egp"] = df["po_received_cost_egp"].astype(float)
    return df