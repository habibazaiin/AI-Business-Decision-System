# Loads and validates aggregated Sales data from PostgreSQL.
# Uses parameterized SQL queries and Pydantic models.
# All database operations are read-only.

from datetime import datetime, time, timedelta
from typing import Optional, Type

import pandas as pd
from pydantic import BaseModel, ValidationError
from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.data.db import get_db_engine
from app.data.schemas.sales_forecast_schema import ProductDemandHistoryRow
from app.data.schemas.sales_schema import (
    SalesQueryFilters,
    DailyProductSales,
    OrderSummary,
    ProductSummary,
    CustomerSummary,
    OrderStatusBreakdown,
)


class SalesLoaderError(Exception):
    """Raised when a Sales data loading operation fails."""


def _build_order_conditions(
    filters: SalesQueryFilters,
    alias: str = "o",
    include_default_status: bool = True,
):
    """Build parameterized SQL conditions for order-related queries."""

    conditions = []
    params = {}

    if filters.start_date is not None:
        conditions.append(f"{alias}.order_date >= :start_date")
        params["start_date"] = datetime.combine(
            filters.start_date, time.min
        )

    if filters.end_date is not None:
        conditions.append(f"{alias}.order_date < :end_date")
        params["end_date"] = datetime.combine(
            filters.end_date + timedelta(days=1), time.min
        )

    if filters.order_status is not None:
        conditions.append(f"{alias}.order_status = :order_status")
        params["order_status"] = filters.order_status

    elif include_default_status:
        conditions.append(f"{alias}.order_status = :default_status")
        params["default_status"] = "completed"

    if filters.customer_id is not None:
        conditions.append(f"{alias}.customer_id = :customer_id")
        params["customer_id"] = filters.customer_id

    return conditions, params


def _run_query(
    query: str,
    params: dict,
    model: Type[BaseModel],
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """Execute a query, validate every row, and return a DataFrame."""

    db_engine = engine or get_db_engine()

    try:
        with db_engine.connect() as connection:
            result = connection.execute(text(query), params)
            rows = result.mappings().all()

        if not rows:
            return pd.DataFrame(columns=list(model.model_fields.keys()))

        validated_rows = [
            model.model_validate(dict(row)).model_dump()
            for row in rows
        ]

        return pd.DataFrame(validated_rows)

    except (ValidationError, Exception) as error:
        raise SalesLoaderError(
            f"Failed to load and validate {model.__name__} data."
        ) from error


def load_daily_product_sales(
    filters: SalesQueryFilters,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """
    Load daily sales aggregated by date and product.

    Default status: completed.
    Grain: one row per date and product.
    """

    conditions, params = _build_order_conditions(filters)

    if filters.product_id is not None:
        conditions.append("oi.product_id = :product_id")
        params["product_id"] = filters.product_id

    where_clause = " AND ".join(conditions) if conditions else "TRUE"

    query = f"""
        SELECT
            o.order_date::date AS sale_date,
            oi.product_id,
            p.product_name,
            p.category,

            SUM(oi.quantity) AS total_quantity,

            SUM(
                oi.quantity * oi.unit_price
            ) AS gross_revenue,

            SUM(
                oi.discount_amount
            ) AS total_discount,

            SUM(
                oi.quantity * oi.unit_price - oi.discount_amount
            ) AS net_revenue,

            COUNT(DISTINCT o.order_id) AS order_count

        FROM sales.orders AS o

        INNER JOIN sales.order_items AS oi
            ON o.order_id = oi.order_id

        INNER JOIN shared.products AS p
            ON oi.product_id = p.product_id

        WHERE {where_clause}

        GROUP BY
            o.order_date::date,
            oi.product_id,
            p.product_name,
            p.category

        ORDER BY
            sale_date,
            oi.product_id
    """

    return _run_query(
        query=query,
        params=params,
        model=DailyProductSales,
        engine=engine,
    )


def load_order_summary(
    filters: SalesQueryFilters,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """
    Load aggregated sales information for each order.

    Default status: completed.
    Grain: one row per order.
    """

    conditions, params = _build_order_conditions(filters)

    if filters.product_id is not None:
        conditions.append("""
            EXISTS (
                SELECT 1
                FROM sales.order_items AS filter_items
                WHERE filter_items.order_id = o.order_id
                  AND filter_items.product_id = :product_id
            )
        """)
        params["product_id"] = filters.product_id

    where_clause = " AND ".join(conditions) if conditions else "TRUE"

    query = f"""
        SELECT
            o.order_id,
            o.order_date,
            o.customer_id,

            COALESCE(o.region, c.region) AS region,
            c.customer_segment,

            o.channel,
            o.order_status,

            COALESCE(SUM(oi.quantity), 0) AS total_quantity,

            COALESCE(
                SUM(oi.quantity * oi.unit_price), 0
            ) AS gross_revenue,

            COALESCE(
                SUM(oi.discount_amount), 0
            ) AS total_discount,

            COALESCE(
                SUM(
                    oi.quantity * oi.unit_price
                    - oi.discount_amount
                ), 0
            ) AS net_revenue,

            COUNT(oi.order_item_id) AS total_items

        FROM sales.orders AS o

        LEFT JOIN shared.customers AS c
            ON o.customer_id = c.customer_id

        LEFT JOIN sales.order_items AS oi
            ON o.order_id = oi.order_id

        WHERE {where_clause}

        GROUP BY
            o.order_id,
            o.order_date,
            o.customer_id,
            o.region,
            c.region,
            c.customer_segment,
            o.channel,
            o.order_status

        ORDER BY o.order_date
    """

    return _run_query(
        query=query,
        params=params,
        model=OrderSummary,
        engine=engine,
    )


def load_product_summary(
    filters: SalesQueryFilters,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """
    Load sales performance aggregated by product.

    Default status: completed.
    Starts from shared.products to preserve products with zero sales.
    """

    conditions, params = _build_order_conditions(filters)

    where_clause = " AND ".join(conditions) if conditions else "TRUE"

    product_condition = ""

    if filters.product_id is not None:
        product_condition = "WHERE p.product_id = :product_id"
        params["product_id"] = filters.product_id

    query = f"""
        WITH product_sales AS (
            SELECT
                oi.product_id,

                SUM(oi.quantity) AS total_quantity,

                SUM(
                    oi.quantity * oi.unit_price
                ) AS gross_revenue,

                SUM(
                    oi.discount_amount
                ) AS total_discount,

                SUM(
                    oi.quantity * oi.unit_price
                    - oi.discount_amount
                ) AS net_revenue,

                COUNT(DISTINCT o.order_id) AS order_count

            FROM sales.order_items AS oi

            INNER JOIN sales.orders AS o
                ON oi.order_id = o.order_id

            WHERE {where_clause}

            GROUP BY oi.product_id
        )

        SELECT
            p.product_id,
            p.product_name,
            p.category,
            p.selling_price,
            p.is_active,

            COALESCE(ps.total_quantity, 0) AS total_quantity,
            COALESCE(ps.gross_revenue, 0) AS gross_revenue,
            COALESCE(ps.total_discount, 0) AS total_discount,
            COALESCE(ps.net_revenue, 0) AS net_revenue,
            COALESCE(ps.order_count, 0) AS order_count

        FROM shared.products AS p

        LEFT JOIN product_sales AS ps
            ON p.product_id = ps.product_id

        {product_condition}

        ORDER BY net_revenue DESC
    """

    return _run_query(
        query=query,
        params=params,
        model=ProductSummary,
        engine=engine,
    )


def load_customer_summary(
    filters: SalesQueryFilters,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """
    Load sales performance aggregated by customer.

    Default status: completed.
    Starts from shared.customers to preserve customers with zero sales.

    If product_id is provided, metrics use only order items of that product,
    and order_count counts only distinct orders containing it. The product
    filter is applied inside the customer_sales CTE, not in the outer WHERE,
    so customers with no matching sales are still returned with zero values.
    """

    conditions, params = _build_order_conditions(filters)

    if filters.product_id is not None:
        conditions.append("oi.product_id = :product_id")
        params["product_id"] = filters.product_id

    where_clause = " AND ".join(conditions) if conditions else "TRUE"

    customer_condition = ""

    if filters.customer_id is not None:
        customer_condition = "WHERE c.customer_id = :customer_id"

    query = f"""
        WITH customer_sales AS (
            SELECT
                o.customer_id,

                COUNT(DISTINCT o.order_id) AS order_count,

                COALESCE(SUM(oi.quantity), 0) AS total_quantity,

                COALESCE(
                    SUM(oi.quantity * oi.unit_price), 0
                ) AS gross_revenue,

                COALESCE(
                    SUM(oi.discount_amount), 0
                ) AS total_discount,

                COALESCE(
                    SUM(
                        oi.quantity * oi.unit_price
                        - oi.discount_amount
                    ), 0
                ) AS net_revenue

            FROM sales.orders AS o

            LEFT JOIN sales.order_items AS oi
                ON o.order_id = oi.order_id

            WHERE {where_clause}

            GROUP BY o.customer_id
        )

        SELECT
            c.customer_id,
            c.region,
            c.customer_segment,

            COALESCE(cs.order_count, 0) AS order_count,
            COALESCE(cs.total_quantity, 0) AS total_quantity,
            COALESCE(cs.gross_revenue, 0) AS gross_revenue,
            COALESCE(cs.total_discount, 0) AS total_discount,
            COALESCE(cs.net_revenue, 0) AS net_revenue

        FROM shared.customers AS c

        LEFT JOIN customer_sales AS cs
            ON c.customer_id = cs.customer_id

        {customer_condition}

        ORDER BY net_revenue DESC
    """

    return _run_query(
        query=query,
        params=params,
        model=CustomerSummary,
        engine=engine,
    )


def load_order_status_breakdown(
    filters: SalesQueryFilters,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """
    Load order totals grouped by status.

    Does not default to completed.
    Preserves cancelled, returned, and other statuses.
    """

    conditions, params = _build_order_conditions(
        filters,
        include_default_status=False,
    )

    where_clause = " AND ".join(conditions) if conditions else "TRUE"

    query = f"""
        SELECT
            o.order_status,

            COUNT(DISTINCT o.order_id) AS order_count,

            COALESCE(
                SUM(oi.quantity), 0
            ) AS total_quantity,

            COALESCE(
                SUM(oi.quantity * oi.unit_price), 0
            ) AS gross_revenue,

            COALESCE(
                SUM(oi.discount_amount), 0
            ) AS total_discount,

            COALESCE(
                SUM(
                    oi.quantity * oi.unit_price
                    - oi.discount_amount
                ), 0
            ) AS net_revenue

        FROM sales.orders AS o

        LEFT JOIN sales.order_items AS oi
            ON o.order_id = oi.order_id

        WHERE {where_clause}

        GROUP BY o.order_status

        ORDER BY o.order_status
    """

    return _run_query(
        query=query,
        params=params,
        model=OrderStatusBreakdown,
        engine=engine,
    )


def load_product_demand_history(
    filters: SalesQueryFilters,
    engine: Optional[Engine] = None,
) -> pd.DataFrame:
    """
    Load daily product demand aggregated by date, product, and region.

    Default status: completed.
    Grain: one row per (sale_date, product_id, region).
    Note: sales.orders and sales.order_items do not contain a warehouse column.
    """

    conditions, params = _build_order_conditions(filters)

    if filters.product_id is not None:
        conditions.append("oi.product_id = :product_id")
        params["product_id"] = filters.product_id

    where_clause = " AND ".join(conditions) if conditions else "TRUE"

    query = f"""
        SELECT
            o.order_date::date AS sale_date,
            oi.product_id,
            p.product_name,
            p.category,
            p.selling_price,
            p.is_active,
            COALESCE(o.region, c.region) AS region,

            SUM(oi.quantity) AS total_quantity,
            SUM(oi.quantity * oi.unit_price) AS gross_revenue,
            SUM(oi.discount_amount) AS total_discount,
            SUM(oi.quantity * oi.unit_price - oi.discount_amount) AS net_revenue,
            COUNT(DISTINCT o.order_id) AS order_count

        FROM sales.orders AS o

        INNER JOIN sales.order_items AS oi
            ON o.order_id = oi.order_id

        INNER JOIN shared.products AS p
            ON oi.product_id = p.product_id

        LEFT JOIN shared.customers AS c
            ON o.customer_id = c.customer_id

        WHERE {where_clause}

        GROUP BY
            o.order_date::date,
            oi.product_id,
            p.product_name,
            p.category,
            p.selling_price,
            p.is_active,
            COALESCE(o.region, c.region)

        ORDER BY
            sale_date,
            oi.product_id,
            region
    """

    return _run_query(
        query=query,
        params=params,
        model=ProductDemandHistoryRow,
        engine=engine,
    )
