"""
Task 2: Sales database data profiling (read-only).

Run from the project root:
    python db_profile.py

Prints the report and saves a copy to db_profile_report.txt, the only file
this script writes.
Exit code is 1 if the connection or any report section fails.

Formulas (line level, then summed):
    gross sales  = quantity * unit_price
    discounts    = COALESCE(discount_amount, 0)
    net revenue  = gross sales - discounts
    units sold   = SUM(quantity)
    AOV          = net revenue / distinct orders that have at least one item

Assumptions:
    - discount_amount is the total discount for the line, not per unit
      (same as app/data/sources/finance_loader.py).
    - Lines with a NULL quantity or unit_price add nothing to gross, discount
      or net revenue, so that net = gross - discount always holds.
    - No tax, shipping or refunds are included.
    - "Completed" means order_status = 'completed' (case/space insensitive).
      No other status is classed as valid or invalid.
    - Units are SUM(quantity) over lines with a quantity, even if unit_price is
      NULL (such a line adds units but no revenue).
    - Dimension tables (orders, products, customers) are joined only through
      rows whose key is unique and not NULL. Rows with a duplicated or NULL
      key are EXCLUDED, never silently picked, so they cannot multiply revenue
      or order counts. This makes the affected metrics incomplete; the size
      of the exclusion is printed up front and in the data quality section.
      Duplicate keys in sales.order_items are not excluded (they may be real
      repeat lines) but are flagged because they could overstate revenue.
    - Safety: the whole run uses ONE read-only REPEATABLE READ transaction.
      Both settings are verified before any profiling query, and every
      statement is also checked to be a SELECT/WITH/SHOW.
"""

import os
import re
import sys

import pandas as pd
from sqlalchemy import inspect, text
from sqlalchemy.exc import DBAPIError

from app.data.db import get_db_engine

REPORT_PATH = "db_profile_report.txt"

TABLES = [
    "sales.orders",
    "sales.order_items",
    "shared.products",
    "shared.customers",
    "shared.suppliers",
    "shared.warehouses",
]

# Columns checked for NULL/blank values (those that do not exist are reported).
IMPORTANT_COLUMNS = {
    "sales.orders": ["order_id", "customer_id", "order_date", "order_status"],
    "sales.order_items": ["order_item_id", "order_id", "product_id", "quantity",
                          "unit_price", "discount_amount"],
    "shared.products": ["product_id", "product_name", "category", "selling_price"],
    "shared.customers": ["customer_id", "customer_segment"],
    "shared.suppliers": ["supplier_id"],
    "shared.warehouses": ["warehouse_id"],
}
OPTIONAL_COLUMNS = {
    "sales.orders": ["channel", "sales_channel", "order_channel", "region", "warehouse_id"],
    "sales.order_items": ["warehouse_id"],
    "shared.products": ["supplier_id"],
}
EXPECTED_KEYS = {
    "sales.orders": "order_id",
    "sales.order_items": "order_item_id",
    "shared.products": "product_id",
    "shared.customers": "customer_id",
    "shared.suppliers": "supplier_id",
    "shared.warehouses": "warehouse_id",
}


def unique_rows(table, key):
    """Rows whose key is unique and not NULL.

    Rows with a duplicated or NULL key are left out instead of choosing one of
    them arbitrarily, so a join on this subquery can never multiply rows.
    """
    return (
        f"(SELECT t.* FROM {table} t WHERE t.{key} IS NOT NULL AND t.{key} NOT IN "
        f"(SELECT {key} FROM {table} WHERE {key} IS NOT NULL "
        f"GROUP BY {key} HAVING COUNT(*) > 1))"
    )


ORDERS = unique_rows("sales.orders", "order_id")
PRODUCTS = unique_rows("shared.products", "product_id")
CUSTOMERS = unique_rows("shared.customers", "customer_id")

KEYED_DIMENSIONS = [
    ("sales.orders", "order_id",
     "order counts, dates, statuses and all revenue linked to these orders are incomplete"),
    ("shared.products", "product_id",
     "product rankings, category totals and price comparison omit these products"),
    ("shared.customers", "customer_id",
     "orders of these customers are shown as '(duplicate customer record)' in segment metrics"),
]

HAS_VALUES = "oi.quantity IS NOT NULL AND oi.unit_price IS NOT NULL"
GROSS = "oi.quantity * oi.unit_price"
DISCOUNT = f"(CASE WHEN {HAS_VALUES} THEN COALESCE(oi.discount_amount, 0) ELSE 0 END)"
NET = f"({GROSS} - {DISCOUNT})"
IS_COMPLETED = "LOWER(TRIM(o.order_status::text)) = 'completed'"

SUMS = f"""
    COALESCE(SUM(oi.quantity), 0) AS units_sold,
    ROUND(COALESCE(SUM({GROSS}), 0)::numeric, 2) AS gross_sales,
    ROUND(COALESCE(SUM({DISCOUNT}), 0)::numeric, 2) AS total_discount,
    ROUND(COALESCE(SUM({NET}), 0)::numeric, 2) AS net_revenue
"""

METRICS = f"""
    COUNT(DISTINCT o.order_id) AS orders_with_items,
    {SUMS},
    ROUND((SUM({NET}) / NULLIF(COUNT(DISTINCT o.order_id), 0))::numeric, 2)
        AS avg_order_value
"""

# Used when starting FROM orders, so orders without items are still counted.
ORDER_METRICS = f"""
    COUNT(DISTINCT o.order_id) AS orders,
    COUNT(DISTINCT oi.order_id) AS orders_with_items,
    {SUMS},
    ROUND((SUM({NET}) / NULLIF(COUNT(DISTINCT oi.order_id), 0))::numeric, 2)
        AS avg_order_value
"""

ITEMS_JOIN = f"""
    FROM sales.order_items oi
    JOIN {ORDERS} o ON o.order_id = oi.order_id
"""

ORDERS_JOIN = f"""
    FROM {ORDERS} o
    LEFT JOIN sales.order_items oi ON oi.order_id = o.order_id
"""

SCOPES = [
    ("COMPLETED orders only", f"WHERE {IS_COMPLETED}"),
    ("ALL statuses (not a valid-sales figure)", ""),
]


class SafetyError(Exception):
    """The read-only guarantees could not be confirmed. The run stops."""


FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|create|alter|drop|truncate|grant|revoke|copy|merge|"
    r"vacuum|call|reindex|refresh|lock)\b", re.IGNORECASE)
ALLOWED_FIRST_WORDS = ("select", "with", "show")


def assert_read_only_sql(sql):
    """Defence in depth: only a single SELECT/WITH/SHOW statement may be sent."""
    bare = re.sub(r"'(?:[^']|'')*'", "''", sql)  # ignore text inside string literals
    bare = re.sub(r"--[^\n]*", "", bare).strip()
    words = bare.split(None, 1)
    if not words or words[0].lower() not in ALLOWED_FIRST_WORDS:
        raise SafetyError("A statement that does not start with SELECT/WITH/SHOW was blocked.")
    if FORBIDDEN_SQL.search(bare):
        raise SafetyError("A statement containing a data-changing keyword was blocked.")
    if ";" in bare.rstrip(";"):
        raise SafetyError("A statement containing several commands was blocked.")


_VERIFIED_CONNECTION = None  # id() of the connection that passed verify_session


def require_verified(conn):
    """Refuse to run queries or metadata inspection on an unverified connection."""
    if _VERIFIED_CONNECTION is None or _VERIFIED_CONNECTION != id(conn):
        raise SafetyError("The read-only REPEATABLE READ session was not verified first.")


def verify_session(conn, report):
    """Both settings must hold before any profiling query or metadata inspection runs."""
    global _VERIFIED_CONNECTION
    read_only = str(conn.execute(text("SHOW transaction_read_only")).scalar()).strip().lower()
    isolation = str(conn.execute(text("SHOW transaction_isolation")).scalar()).strip().lower()
    report.write(f"transaction_read_only  = {read_only}")
    report.write(f"transaction_isolation  = {isolation}")
    if read_only != "on":
        raise SafetyError("transaction_read_only is not 'on'. Nothing was profiled.")
    if isolation != "repeatable read":
        raise SafetyError("transaction_isolation is not 'repeatable read'. Nothing was profiled.")
    _VERIFIED_CONNECTION = id(conn)
    report.write("Session verified: read-only, one REPEATABLE READ snapshot for all sections.")


class Report:
    def __init__(self):
        self.lines = []

    def write(self, message=""):
        print(message)
        self.lines.append(str(message))

    def section(self, title):
        self.write(f"\n{'=' * 78}\n{title}\n{'=' * 78}")

    def table(self, title, df):
        self.write(f"\n--- {title} ---")
        self.write("(no rows)" if df.empty else df.to_string(index=False))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(self.lines) + "\n")


def query(conn, sql, label=None):
    """Run one SELECT. If it fails, label (a fixed text written in this script) is
    attached to the error so the report names the query that failed."""
    require_verified(conn)
    assert_read_only_sql(sql)
    try:
        return pd.read_sql(text(sql), conn)
    except SafetyError:
        raise
    except Exception as error:
        if label:
            error.query_label = label
        raise


def scalar(conn, sql, label=None):
    require_verified(conn)
    assert_read_only_sql(sql)
    try:
        value = conn.execute(text(sql)).scalar()
    except SafetyError:
        raise
    except Exception as error:
        if label:
            error.query_label = label
        raise
    return 0 if value is None else value


def pct(part, total):
    return round(100.0 * part / total, 2) if total else 0.0


def column_names(conn, table):
    """Column names from SQLAlchemy's Inspector.

    inspect(conn) is bound to this very connection, so its catalog SELECTs run
    inside the verified read-only transaction (the database enforces it).
    """
    require_verified(conn)
    schema, name = table.split(".")
    return [c["name"] for c in inspect(conn).get_columns(name, schema=schema)]


def primary_key_columns(conn, table):
    """Declared primary key columns (same connection and transaction as above)."""
    require_verified(conn)
    schema, name = table.split(".")
    return inspect(conn).get_pk_constraint(name, schema=schema)["constrained_columns"]


def first_column(columns, table, candidates):
    return next((c for c in candidates if c in columns[table]), None)


SECRET_TEXT = re.compile(
    r"postgres(?:ql)?(?:\+\w+)?://\S+|password\S*|\b\d{1,3}(?:\.\d{1,3}){3}\b", re.IGNORECASE)


def describe_error(error):
    """A short error message that cannot leak connection details or row values.

    Database errors keep their first line (with quoted values removed for data
    errors). Other errors show only the type and the line in this script. The SQL
    text is never printed. pandas wraps database errors in its own DatabaseError,
    so the chain of causes is followed to the SQLAlchemy/DBAPI error underneath.
    """
    line = None
    trace = error.__traceback__
    while trace is not None:
        if os.path.basename(trace.tb_frame.f_code.co_filename) == os.path.basename(__file__):
            line = trace.tb_lineno
        trace = trace.tb_next
    where = f" (db_profile.py line {line})" if line else ""
    label = getattr(error, "query_label", None)
    if label:
        where += f" [query: {label}]"
    wrapper = error
    for _ in range(5):  # unwrap pandas DatabaseError -> SQLAlchemy DBAPIError
        if isinstance(error, DBAPIError) or error.__cause__ is None:
            break
        error = error.__cause__
    if not isinstance(error, DBAPIError):
        error = wrapper
    if isinstance(error, DBAPIError):
        code = getattr(error.orig, "pgcode", None) or "no code"
        lines = str(error.orig).strip().splitlines()
        message = lines[0] if lines else ""
        if code[:2] in ("22", "23"):  # data errors can quote a stored value
            message = re.sub(r'"[^"]*"|\'[^\']*\'', "<redacted>", message)
        message = SECRET_TEXT.sub("<redacted>", message)
        return f"{type(error.orig).__name__} [{code}]: {message}{where}"
    return f"{type(error).__name__}{where}"


def safe_table(conn, report, title, sql, problems):
    """Run one report query in its own savepoint; record a failure and go on."""
    try:
        with conn.begin_nested():
            report.table(title, query(conn, sql))
    except SafetyError:
        raise
    except Exception as error:
        problems.append(title)
        report.write(f"\nERROR in '{title}': {describe_error(error)}")


def key_precheck(conn, report, columns, facts):
    """Count rows that metrics must leave out because their key is NULL or duplicated."""
    report.section("KEY RELIABILITY PRE-CHECK (applies to every section below)")
    facts["excluded"] = {}
    rows = []
    for table, key, _ in KEYED_DIMENSIONS:
        if key not in columns[table]:
            report.write(f"{table}.{key} does not exist; cannot check.")
            continue
        total = scalar(conn, f"SELECT COUNT(*) FROM {table}")
        usable = scalar(conn, f"SELECT COUNT(*) FROM {unique_rows(table, key)} u")
        null_keys = scalar(conn, f"SELECT COUNT(*) FROM {table} WHERE {key} IS NULL")
        duplicated = scalar(conn, f"""
            SELECT COUNT(*) FROM (SELECT {key} FROM {table} WHERE {key} IS NOT NULL
                                  GROUP BY {key} HAVING COUNT(*) > 1) d""")
        facts["excluded"][table] = int(total - usable)
        rows.append({"table": table, "key": key, "rows": int(total), "null_key_rows": int(null_keys),
                     "duplicated_keys": int(duplicated), "rows_excluded": int(total - usable),
                     "excluded_pct": pct(total - usable, total)})
    report.table("Rows excluded from metrics (NULL or duplicated key)", pd.DataFrame(rows))
    affected = [(t, note) for t, k, note in KEYED_DIMENSIONS if facts["excluded"].get(t)]
    if affected:
        report.write("\nRELIABILITY WARNING: some metrics below are INCOMPLETE.")
        for table, note in affected:
            report.write(f"  - {table}: {facts['excluded'][table]} row(s) excluded; {note}.")
    else:
        report.write("\nNo NULL or duplicated keys in orders, products or customers.")


def database_overview(conn, report, columns):
    report.section("1. DATABASE OVERVIEW")

    counts = [
        {"table": t, "rows": int(scalar(conn, f"SELECT COUNT(*) FROM {t}"))}
        for t in TABLES
    ]
    report.table("Row counts", pd.DataFrame(counts))
    empty = [c["table"] for c in counts if c["rows"] == 0]
    if empty:
        report.write(f"WARNING: empty tables: {', '.join(empty)}")

    item_key = (
        "COUNT(DISTINCT order_item_id)"
        if "order_item_id" in columns["sales.order_items"]
        else "COUNT(*)"
    )
    report.table("Distinct entities", query(conn, f"""
        SELECT
            (SELECT COUNT(DISTINCT order_id) FROM sales.orders) AS orders,
            (SELECT {item_key} FROM sales.order_items) AS order_items,
            (SELECT COUNT(DISTINCT customer_id) FROM shared.customers) AS customers,
            (SELECT COUNT(DISTINCT product_id) FROM shared.products) AS products,
            (SELECT COUNT(DISTINCT customer_id) FROM sales.orders) AS customers_with_orders
    """))

    flag = first_column(columns, "shared.products",
                        ["is_active", "active", "product_status", "status"])
    if flag:
        report.table(f"Products by shared.products.{flag}", query(conn, f"""
            SELECT {flag} AS {flag}, COUNT(*) AS products
            FROM shared.products GROUP BY {flag} ORDER BY products DESC
        """))
    else:
        report.write(
            "\nActive/inactive: NOT AVAILABLE. No status column found in "
            f"shared.products. Columns: {columns['shared.products']}"
        )


def time_coverage(conn, report):
    report.section("2. ORDERS AND TIME COVERAGE (all statuses)")

    report.table("Date range", query(conn, f"""
        SELECT MIN(o.order_date) AS first_order, MAX(o.order_date) AS last_order,
               COUNT(DISTINCT o.order_date::date) AS distinct_dates,
               COUNT(*) FILTER (WHERE o.order_date IS NULL) AS null_dates
        FROM {ORDERS} o
    """))

    daily = query(conn, f"""
        SELECT o.order_date::date AS date, COUNT(*) AS orders
        FROM {ORDERS} o WHERE o.order_date IS NOT NULL
        GROUP BY 1 ORDER BY 1
    """)
    if daily.empty:
        report.write("\nNo dated orders found.")
        return

    daily["date"] = pd.to_datetime(daily["date"])
    series = daily.set_index("date")["orders"]
    full = series.reindex(pd.date_range(series.index.min(), series.index.max()), fill_value=0)

    monthly = full.groupby([full.index.year, full.index.month]).agg(["sum", "count", "mean"])
    monthly.index.names = ["year", "month"]
    monthly.columns = ["orders", "days_in_range", "orders_per_day"]
    report.table("Orders by year and month", monthly.round(2).reset_index())

    report.table(
        "Orders per month: distribution",
        monthly["orders"].describe().round(2).rename_axis("statistic").reset_index(),
    )
    report.table(
        "Orders per calendar day: distribution (zero-order days included)",
        full.describe().round(2).rename("orders").rename_axis("statistic").reset_index(),
    )

    weekday = full.groupby([full.index.dayofweek, full.index.day_name()]).agg(["sum", "mean"])
    weekday.index.names = ["n", "weekday"]
    weekday = weekday.reset_index().drop(columns="n")
    weekday.columns = ["weekday", "orders", "avg_per_day"]
    report.table("Orders by weekday", weekday.round(2))

    busiest = series.sort_values(ascending=False).head(10)
    report.table("10 busiest days", busiest.rename_axis("date").reset_index())

    missing = full[full == 0].index
    report.write(f"\nCalendar days in range: {len(full)}")
    report.write(f"Days with no orders:    {len(missing)}")
    if len(missing):
        # Collapse consecutive missing days into ranges.
        days = pd.Series(missing)
        group = (days.diff() != pd.Timedelta(days=1)).cumsum()
        gaps = days.groupby(group).agg(["min", "max", "count"])
        gaps.columns = ["gap_start", "gap_end", "days"]
        report.table("Missing date ranges", gaps)


def status_analysis(conn, report):
    report.section("3. ORDER STATUS ANALYSIS")

    report.table("Orders, quantities and revenue by status", query(conn, f"""
        WITH per_order AS (
            SELECT oi.order_id, SUM(oi.quantity) AS units,
                   SUM({GROSS}) AS gross, SUM({NET}) AS net
            FROM sales.order_items oi GROUP BY oi.order_id
        )
        SELECT o.order_status,
               COUNT(*) AS orders,
               ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_orders,
               COUNT(*) FILTER (WHERE p.order_id IS NULL) AS orders_without_items,
               COALESCE(SUM(p.units), 0) AS units,
               ROUND(COALESCE(SUM(p.gross), 0)::numeric, 2) AS gross_sales,
               ROUND(COALESCE(SUM(p.net), 0)::numeric, 2) AS net_revenue
        FROM {ORDERS} o
        LEFT JOIN per_order p ON p.order_id = o.order_id
        GROUP BY o.order_status
        ORDER BY orders DESC
    """))


def revenue_analysis(conn, report):
    report.section("4. SALES AND REVENUE ANALYSIS")
    report.write(__doc__[__doc__.index("Formulas"):].strip())

    report.table("Overall (ALL statuses, not a valid-sales figure)",
                 query(conn, f"SELECT {METRICS} {ITEMS_JOIN}", label="revenue: overall"))
    report.table("By order status", query(conn, f"""
        SELECT o.order_status, {METRICS} {ITEMS_JOIN}
        GROUP BY o.order_status ORDER BY net_revenue DESC
    """, label="revenue: by order status"))
    report.table("Completed orders only",
                 query(conn, f"SELECT {METRICS} {ITEMS_JOIN} WHERE {IS_COMPLETED}",
                       label="revenue: completed orders only"))

    report.write(
        "\nThe tables above count only orders that have order lines "
        "(avg_order_value divides by those orders)."
    )
    rows = []
    for label, where in SCOPES:
        row = query(conn, f"""
            SELECT COUNT(*) AS orders,
                   COUNT(*) FILTER (WHERE l.order_id IS NULL) AS orders_without_lines
            FROM {ORDERS} o
            LEFT JOIN (SELECT DISTINCT order_id FROM sales.order_items
                       WHERE order_id IS NOT NULL) l ON l.order_id = o.order_id
            {where}
        """, label=f"revenue: orders without lines, {label}").iloc[0]
        rows.append({"scope": label, "orders": int(row["orders"]),
                     "orders_without_lines": int(row["orders_without_lines"]),
                     "pct_without_lines": pct(row["orders_without_lines"], row["orders"])})
    report.table("Orders without order lines (excluded from the metrics above)", pd.DataFrame(rows))


def product_analysis(conn, report):
    report.section("5. PRODUCT ANALYSIS")

    products = query(conn, f"""
        SELECT p.product_id, p.product_name, p.category, p.selling_price,
               COUNT(oi.product_id) AS lines_all,
               COUNT(oi.product_id) FILTER (WHERE {IS_COMPLETED}) AS lines_completed,
               COALESCE(SUM(oi.quantity) FILTER (WHERE {IS_COMPLETED}), 0) AS units_sold,
               ROUND(COALESCE(SUM({NET}) FILTER (WHERE {IS_COMPLETED}), 0)::numeric, 2)
                   AS net_revenue
        FROM {PRODUCTS} p
        LEFT JOIN sales.order_items oi ON oi.product_id = p.product_id
        LEFT JOIN {ORDERS} o ON o.order_id = oi.order_id
        GROUP BY p.product_id, p.product_name, p.category, p.selling_price
        ORDER BY p.product_id
    """)
    if products.empty:
        report.write("\nNo products found.")
        return

    report.write(f"\nProducts in catalogue:               {len(products)}")
    report.write(f"With order lines (any status):       {(products.lines_all > 0).sum()}")
    report.write(f"With completed sales:                {(products.lines_completed > 0).sum()}")
    report.table(
        "Products without completed sales",
        products.loc[products.lines_completed == 0,
                     ["product_id", "product_name", "category", "lines_all"]],
    )

    sold = products[products.lines_completed > 0]
    shown = ["product_id", "product_name", "category", "units_sold", "net_revenue"]
    report.write("\nRankings and category totals below use COMPLETED orders only.")
    report.table("Top 10 by quantity sold", sold.sort_values(
        ["units_sold", "product_id"], ascending=[False, True]).head(10)[shown])
    report.table("Top 10 by net revenue", sold.sort_values(
        ["net_revenue", "product_id"], ascending=[False, True]).head(10)[shown])
    report.table("Bottom 10 by quantity sold (products with sales)", sold.sort_values(
        ["units_sold", "product_id"]).head(10)[shown])

    category = (
        products.assign(sold=products.lines_completed > 0)
        .groupby("category", dropna=False)
        .agg(products=("product_id", "count"), products_sold=("sold", "sum"),
             units_sold=("units_sold", "sum"), net_revenue=("net_revenue", "sum"))
        .sort_values("net_revenue", ascending=False)
        .reset_index()
    )
    total = category.net_revenue.sum()
    category["revenue_share_pct"] = (100 * category.net_revenue / total).round(2) if total else 0.0
    report.table("Sales by category", category.round(2))

    price_match = "ROUND(oi.unit_price::numeric, 2) {} ROUND(p.selling_price::numeric, 2)"
    report.write("\nHistorical unit_price vs current selling_price (all statuses, before discount)")
    report.table("Line-level comparison", query(conn, f"""
        SELECT COUNT(*) AS lines,
               COUNT(*) FILTER (WHERE {price_match.format('=')}) AS same,
               COUNT(*) FILTER (WHERE {price_match.format('<')}) AS historical_lower,
               COUNT(*) FILTER (WHERE {price_match.format('>')}) AS historical_higher,
               COUNT(*) FILTER (WHERE oi.unit_price IS NULL OR p.selling_price IS NULL)
                   AS not_comparable
        FROM sales.order_items oi
        JOIN {PRODUCTS} p ON p.product_id = oi.product_id
    """))
    report.table("Per product", query(conn, f"""
        SELECT p.product_id, p.selling_price AS current_price,
               MIN(oi.unit_price) AS min_historical,
               ROUND(AVG(oi.unit_price)::numeric, 2) AS avg_historical,
               MAX(oi.unit_price) AS max_historical,
               COUNT(DISTINCT oi.unit_price) AS distinct_prices,
               ROUND((100 * (AVG(oi.unit_price) - p.selling_price)
                     / NULLIF(p.selling_price, 0))::numeric, 2) AS avg_diff_pct
        FROM {PRODUCTS} p
        JOIN sales.order_items oi ON oi.product_id = p.product_id
        GROUP BY p.product_id, p.selling_price
        ORDER BY p.product_id
    """))


def customer_analysis(conn, report, columns):
    report.section("6. CUSTOMER ANALYSIS (aggregates only, no personal data)")

    report.table("Customers and order linkage", query(conn, f"""
        SELECT
            (SELECT COUNT(*) FROM shared.customers) AS customer_rows,
            (SELECT COUNT(DISTINCT customer_id) FROM shared.customers) AS distinct_customers,
            COUNT(DISTINCT o.customer_id) AS customers_with_orders,
            COUNT(DISTINCT o.customer_id) FILTER (WHERE {IS_COMPLETED})
                AS customers_with_completed_orders,
            COUNT(*) FILTER (WHERE o.customer_id IS NOT NULL) AS orders_with_customer_id,
            COUNT(*) FILTER (WHERE o.customer_id IS NULL) AS orders_without_customer_id
        FROM {ORDERS} o
    """))

    report.write(
        "\nRepeat purchase rate = customers with 2 or more distinct orders"
        "\n                       / customers with 1 or more orders * 100"
        "\nOrders without a customer_id are excluded."
    )
    rows = []
    for label, where in SCOPES:
        condition = f"{where} AND" if where else "WHERE"
        result = query(conn, f"""
            SELECT COUNT(*) AS buyers,
                   COUNT(*) FILTER (WHERE n >= 2) AS repeat_buyers,
                   COALESCE(MAX(n), 0) AS max_orders_per_customer,
                   ROUND(AVG(n), 2) AS avg_orders_per_customer
            FROM (
                SELECT o.customer_id, COUNT(DISTINCT o.order_id) AS n
                FROM {ORDERS} o {condition} o.customer_id IS NOT NULL
                GROUP BY o.customer_id
            ) per_customer
        """).iloc[0]
        rows.append({
            "scope": label,
            "customers_with_orders": int(result["buyers"]),
            "with_multiple_orders": int(result["repeat_buyers"]),
            "repeat_rate_pct": pct(result["repeat_buyers"], result["buyers"]),
            "avg_orders": result["avg_orders_per_customer"],
            "max_orders": int(result["max_orders_per_customer"]),
        })
    report.table("Repeat purchases", pd.DataFrame(rows))

    if "customer_segment" not in columns["shared.customers"]:
        report.write("\nSegment analysis NOT AVAILABLE: shared.customers has no customer_segment.")
        return

    segment = "COALESCE(NULLIF(TRIM({}.customer_segment::text), ''), '(missing)')"
    report.table("Customer distribution by customer_segment", query(conn, f"""
        SELECT {segment.format('c')} AS customer_segment,
               COUNT(*) AS customers,
               ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_customers
        FROM {CUSTOMERS} c
        GROUP BY 1 ORDER BY customers DESC
    """))

    label_sql = f"""
        CASE WHEN o.customer_id IS NULL THEN '(order has no customer_id)'
             WHEN c.customer_id IS NULL AND EXISTS (
                 SELECT 1 FROM shared.customers x WHERE x.customer_id = o.customer_id)
                 THEN '(duplicate customer record)'
             WHEN c.customer_id IS NULL THEN '(customer not found)'
             ELSE {segment.format('c')} END
    """
    for label, where in SCOPES:
        report.table(f"Sales by customer_segment - {label}", query(conn, f"""
            SELECT {label_sql} AS customer_segment,
                   COUNT(DISTINCT o.customer_id) AS buying_customers,
                   {ORDER_METRICS}
            {ORDERS_JOIN}
            LEFT JOIN {CUSTOMERS} c ON c.customer_id = o.customer_id
            {where}
            GROUP BY 1 ORDER BY net_revenue DESC
        """))


def data_quality_counts(conn, columns):
    """Run every check, each in its own savepoint.

    Returns (results, failed): results is a list of dicts with area, check,
    count and base; failed lists checks that could not run (with the error).
    """
    results, failed = [], []

    def value(label, sql):
        try:
            with conn.begin_nested():
                return int(scalar(conn, sql))
        except SafetyError:
            raise
        except Exception as error:
            failed.append({"check": label, "error": describe_error(error)})
            return None

    def run(area, check, sql, base):
        count = value(check, sql)
        if count is not None:
            results.append({"area": area, "check": check, "count": count, "base": int(base)})

    totals = {t: value(f"row count of {t}", f"SELECT COUNT(*) FROM {t}") or 0 for t in TABLES}

    # NULL or blank values.
    for table, important in IMPORTANT_COLUMNS.items():
        wanted = important + [c for c in OPTIONAL_COLUMNS.get(table, []) if c in columns[table]]
        for column in wanted:
            if column in columns[table]:
                run("null", f"{table}.{column} is NULL or blank", f"""
                    SELECT COUNT(*) FROM {table}
                    WHERE NULLIF(TRIM({column}::text), '') IS NULL
                """, totals[table])

    # Duplicate keys (expected key if the column exists, else the declared primary key).
    for table in TABLES:
        try:
            with conn.begin_nested():
                declared = primary_key_columns(conn, table)
        except SafetyError:
            raise
        except Exception as error:
            declared = []
            failed.append({"check": f"primary key lookup of {table}", "error": describe_error(error)})
        keys = [EXPECTED_KEYS[table]] if EXPECTED_KEYS[table] in columns[table] else declared
        if not keys:
            continue
        key_list = ", ".join(keys)
        note = "declared PK: " + (", ".join(declared) if declared else "NONE")
        run("duplicate", f"{table} extra rows per {key_list} ({note})", f"""
            SELECT COALESCE(SUM(n - 1), 0) FROM (
                SELECT COUNT(*) AS n FROM {table} GROUP BY {key_list} HAVING COUNT(*) > 1
            ) d
        """, totals[table])

    # Orphan references. NULL references are counted above, not here.
    references = [
        ("sales.order_items", "order_id", "sales.orders"),
        ("sales.order_items", "product_id", "shared.products"),
        ("sales.orders", "customer_id", "shared.customers"),
        ("sales.orders", "warehouse_id", "shared.warehouses"),
        ("sales.order_items", "warehouse_id", "shared.warehouses"),
        ("shared.products", "supplier_id", "shared.suppliers"),
    ]
    for child, column, parent in references:
        if column in columns[child] and column in columns[parent]:
            run("orphan", f"{child}.{column} not found in {parent}", f"""
                SELECT COUNT(*) FROM {child} c
                WHERE c.{column} IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM {parent} p WHERE p.{column} = c.{column})
            """, totals[child])

    run("orphan", "orders with no order lines", """
        SELECT COUNT(*) FROM sales.orders o
        WHERE NOT EXISTS (SELECT 1 FROM sales.order_items oi WHERE oi.order_id = o.order_id)
    """, totals["sales.orders"])

    # Order line values.
    line_checks = {
        "quantity = 0": "oi.quantity = 0",
        "quantity < 0": "oi.quantity < 0",
        "unit_price = 0": "oi.unit_price = 0",
        "unit_price < 0": "oi.unit_price < 0",
        "discount_amount < 0": "oi.discount_amount < 0",
        "discount = gross line value (gross > 0)":
            f"{GROSS} > 0 AND oi.discount_amount = {GROSS}",
        "discount > gross line value (gross > 0)":
            f"{GROSS} > 0 AND oi.discount_amount > {GROSS}",
    }
    for check, condition in line_checks.items():
        run("value", check, f"SELECT COUNT(*) FROM sales.order_items oi WHERE {condition}",
            totals["sales.order_items"])

    # Dates: the stored type first (a text column can hold invalid dates).
    try:
        with conn.begin_nested():
            order_date_type = conn.execute(text(
                "SELECT data_type FROM information_schema.columns "
                "WHERE table_schema = :schema AND table_name = :table AND column_name = :column"),
                {"schema": "sales", "table": "orders", "column": "order_date"}).scalar()
    except SafetyError:
        raise
    except Exception as error:
        order_date_type = None
        failed.append({"check": "order_date column type", "error": describe_error(error)})
    if order_date_type is not None:
        is_temporal = order_date_type in ("date", "timestamp without time zone",
                                          "timestamp with time zone")
        results.append({"area": "date",
                        "check": f"order_date stored as '{order_date_type}', not a date/timestamp",
                        "count": 0 if is_temporal else totals["sales.orders"],
                        "base": totals["sales.orders"]})
    date_checks = {
        "order_date in the future": "order_date::date > CURRENT_DATE",
        "order_date before 2000-01-01": "order_date::date < DATE '2000-01-01'",
    }
    for check, condition in date_checks.items():
        run("date", check, f"SELECT COUNT(*) FROM sales.orders WHERE {condition}",
            totals["sales.orders"])

    # Status values.
    run("status", "order_status not in lower-case trimmed form", """
        SELECT COUNT(*) FROM sales.orders
        WHERE order_status::text <> LOWER(TRIM(order_status::text))
    """, totals["sales.orders"])

    # Suspicious records. These need review; they are not necessarily errors.
    run("suspicious", "extra lines repeating the same order_id + product_id", """
        SELECT COALESCE(SUM(n - 1), 0) FROM (
            SELECT COUNT(*) AS n FROM sales.order_items
            GROUP BY order_id, product_id HAVING COUNT(*) > 1
        ) d
    """, totals["sales.order_items"])

    run("suspicious", "quantity above Q3 + 3*IQR", """
        WITH q AS (
            SELECT percentile_cont(0.25) WITHIN GROUP (ORDER BY quantity) AS q1,
                   percentile_cont(0.75) WITHIN GROUP (ORDER BY quantity) AS q3
            FROM sales.order_items
        )
        SELECT COUNT(*) FROM sales.order_items oi, q
        WHERE oi.quantity > q.q3 + 3 * (q.q3 - q.q1)
    """, totals["sales.order_items"])

    if "selling_price" in columns["shared.products"]:
        run("suspicious", "product selling_price <= 0",
            "SELECT COUNT(*) FROM shared.products WHERE selling_price <= 0",
            totals["shared.products"])
        run("suspicious", "unit_price over 3x or under 1/3 of current selling_price", f"""
            SELECT COUNT(*) FROM sales.order_items oi
            JOIN {PRODUCTS} p ON p.product_id = oi.product_id
            WHERE p.selling_price > 0 AND oi.unit_price > 0
              AND (oi.unit_price > 3 * p.selling_price
                   OR 3 * oi.unit_price < p.selling_price)
        """, totals["sales.order_items"])

    days = value("distinct order dates", f"""
        SELECT COUNT(DISTINCT o.order_date::date) FROM {ORDERS} o""") or 0
    run("suspicious", "days with order count above mean + 3 std dev", f"""
        WITH daily AS (
            SELECT o.order_date::date AS d, COUNT(*) AS n FROM {ORDERS} o
            WHERE o.order_date IS NOT NULL GROUP BY 1
        )
        SELECT COUNT(*) FROM daily
        WHERE n > (SELECT AVG(n) + 3 * COALESCE(STDDEV_SAMP(n), 0) FROM daily)
    """, days)

    return results, failed


def duplicate_impact(conn, report, columns, problems):
    """How much revenue/orders sit behind duplicated or NULL keys."""
    report.write("\nDuplicate-key impact on metrics")
    if "order_id" in columns["sales.orders"] and "order_id" in columns["sales.order_items"]:
        safe_table(conn, report, "Orders with a duplicated order_id: lines and revenue left out of "
                   "ALL order-based metrics", f"""
            WITH dup AS (SELECT order_id FROM sales.orders WHERE order_id IS NOT NULL
                         GROUP BY order_id HAVING COUNT(*) > 1)
            SELECT (SELECT COUNT(*) FROM dup) AS duplicated_order_ids,
                   COUNT(oi.order_id) AS order_lines_affected,
                   ROUND(COALESCE(SUM({NET}), 0)::numeric, 2) AS net_revenue_left_out
            FROM dup JOIN sales.order_items oi ON oi.order_id = dup.order_id
        """, problems)
    if "product_id" in columns["shared.products"] and "product_id" in columns["sales.order_items"]:
        safe_table(conn, report, "Products with a duplicated product_id: lines and revenue left out "
                   "of PRODUCT-level metrics (still in overall revenue)", f"""
            WITH dup AS (SELECT product_id FROM shared.products WHERE product_id IS NOT NULL
                         GROUP BY product_id HAVING COUNT(*) > 1)
            SELECT (SELECT COUNT(*) FROM dup) AS duplicated_product_ids,
                   COUNT(oi.product_id) AS order_lines_affected,
                   ROUND(COALESCE(SUM({NET}), 0)::numeric, 2) AS net_revenue_left_out
            FROM dup JOIN sales.order_items oi ON oi.product_id = dup.product_id
        """, problems)
    if "customer_id" in columns["shared.customers"] and "customer_id" in columns["sales.orders"]:
        safe_table(conn, report, "Customers with a duplicated customer_id: orders whose segment is "
                   "unknown (still in overall revenue)", f"""
            WITH dup AS (SELECT customer_id FROM shared.customers WHERE customer_id IS NOT NULL
                         GROUP BY customer_id HAVING COUNT(*) > 1)
            SELECT (SELECT COUNT(*) FROM dup) AS duplicated_customer_ids,
                   COUNT(DISTINCT o.order_id) AS orders_affected
            FROM dup JOIN {ORDERS} o ON o.customer_id = dup.customer_id
        """, problems)
    if "order_item_id" in columns["sales.order_items"]:
        safe_table(conn, report, "Duplicated order_item_id in sales.order_items: revenue in those "
                   "rows MAY BE DOUBLE COUNTED (rows are kept in totals)", f"""
            WITH dup AS (SELECT order_item_id FROM sales.order_items
                         WHERE order_item_id IS NOT NULL
                         GROUP BY order_item_id HAVING COUNT(*) > 1)
            SELECT (SELECT COUNT(*) FROM dup) AS duplicated_item_ids,
                   COUNT(oi.order_item_id) AS rows_involved,
                   ROUND(COALESCE(SUM({NET}), 0)::numeric, 2) AS net_revenue_in_those_rows
            FROM sales.order_items oi JOIN dup ON dup.order_item_id = oi.order_item_id
        """, problems)


def data_quality(conn, report, columns, facts):
    report.section("7. DATA QUALITY (all statuses)")
    problems = []

    results, failed = data_quality_counts(conn, columns)
    facts["quality"] = results
    facts["quality_failed"] = failed

    table = pd.DataFrame(results, columns=["area", "check", "count", "base"])
    table["pct"] = [pct(r["count"], r["base"]) for r in results]
    table = table.rename(columns={"base": "out_of"})

    found = table[table["count"] > 0]
    report.write(f"\nChecks run: {len(table)}. Checks with findings: {len(found)}. "
                 f"Checks that could not run: {len(failed)}.")
    report.table("Findings (count > 0)", found)
    report.table("Checks with no findings", table.loc[table["count"] == 0, ["area", "check"]])
    if failed:
        report.table("Checks that could not run", pd.DataFrame(failed))
        problems.append(f"data quality ({len(failed)} checks could not run)")

    missing = [
        f"{t}.{c}" for t, cols in IMPORTANT_COLUMNS.items() for c in cols if c not in columns[t]
    ]
    if missing:
        report.write(f"\nExpected columns that do not exist (not checked): {', '.join(missing)}")

    duplicate_impact(conn, report, columns, problems)
    return problems


def find_dimension(columns, kind):
    """Locate a channel or region column. Returns (source, expression, join) or None."""
    if kind == "channel":
        column = first_column(columns, "sales.orders",
                              ["channel", "sales_channel", "order_channel"])
        return (f"sales.orders.{column}", f"o.{column}", "") if column else None

    column = first_column(columns, "sales.orders",
                          ["region", "sales_region", "shipping_region"])
    if column:
        return f"sales.orders.{column}", f"o.{column}", ""
    if "region" in columns["shared.customers"] and "customer_id" in columns["sales.orders"]:
        return ("shared.customers.region (the customer's region)", "d.region",
                f"LEFT JOIN {CUSTOMERS} d ON d.customer_id = o.customer_id")
    if "region" in columns["shared.warehouses"]:
        for alias, table in (("o", "sales.orders"), ("oi", "sales.order_items")):
            if "warehouse_id" in columns[table]:
                warehouses = unique_rows("shared.warehouses", "warehouse_id")
                return ("shared.warehouses.region (the fulfilling warehouse's region)",
                        "d.region",
                        f"LEFT JOIN {warehouses} d ON d.warehouse_id = {alias}.warehouse_id")
    return None


def daily_sales(conn, where):
    condition = f"{where} AND" if where else "WHERE"
    daily = query(conn, f"""
        SELECT o.order_date::date AS date,
               COUNT(DISTINCT o.order_id) AS orders, {SUMS}
        {ORDERS_JOIN}
        {condition} o.order_date IS NOT NULL
        GROUP BY 1 ORDER BY 1
    """)
    daily["date"] = pd.to_datetime(daily["date"])
    return daily


def period_trend(daily, freq, first, last):
    """Totals per month ('M') or week ('W'), with empty periods shown as zero.

    Weeks are pandas 'W' periods (W-SUN): Monday to Sunday.
    days_covered is how many days of the period lie inside [first, last].
    partial_period = 'yes' when that is fewer than all days of the period.
    The *_per_day columns divide by days_covered, so a partial period can be
    compared with a full one; the totals themselves cannot.
    """
    first, last = pd.Timestamp(first).normalize(), pd.Timestamp(last).normalize()
    values = ["orders", "units_sold", "gross_sales", "total_discount", "net_revenue"]
    periods = daily["date"].dt.to_period(freq)
    totals = daily.groupby(periods)[values].sum()
    totals = totals.reindex(pd.period_range(first, last, freq=freq), fill_value=0)
    starts = [p.start_time.normalize() for p in totals.index]
    ends = [p.end_time.normalize() for p in totals.index]
    totals["days_covered"] = [(min(e, last) - max(s, first)).days + 1 for s, e in zip(starts, ends)]
    totals["partial_period"] = ["yes" if s < first or e > last else "" for s, e in zip(starts, ends)]
    days = totals["days_covered"].where(totals["days_covered"] > 0)  # no division by zero
    totals["orders_per_day"] = totals["orders"] / days
    totals["net_revenue_per_day"] = totals["net_revenue"] / days
    totals.index = totals.index.astype(str)
    return totals.rename_axis("period").reset_index().round(2)


def complete_week_bounds(first, last):
    """First Monday and last Sunday that bound whole Monday-Sunday weeks inside [first, last].

    Returns (start, end, number_of_complete_weeks); 0 weeks if none fit.
    """
    first, last = pd.Timestamp(first).normalize(), pd.Timestamp(last).normalize()
    start = first + pd.Timedelta(days=(7 - first.weekday()) % 7)
    end = last - pd.Timedelta(days=(last.weekday() + 1) % 7)
    weeks = ((end - start).days + 1) // 7 if end >= start else 0
    return start, end, weeks


def sales_dimensions(conn, report, columns):
    report.section("8. SALES DIMENSIONS AND TRENDS")

    for kind in ("channel", "region"):
        found = find_dimension(columns, kind)
        if not found:
            report.write(f"\nBy {kind}: NOT AVAILABLE. No {kind} column was found.")
            continue
        source, expression, join = found
        report.write(f"\n{kind.title()} source: {source}")
        for label, where in SCOPES:
            report.table(f"By {kind} - {label}", query(conn, f"""
                SELECT COALESCE(NULLIF(TRIM(({expression})::text), ''), '(missing)') AS {kind},
                       {ORDER_METRICS}
                {ORDERS_JOIN}
                {join}
                {where}
                GROUP BY 1 ORDER BY net_revenue DESC
            """))

    bounds = query(conn, f"""
        SELECT MIN(o.order_date::date) AS first, MAX(o.order_date::date) AS last
        FROM {ORDERS} o
    """).iloc[0]
    if pd.isna(bounds["first"]):
        report.write("\nTrends: no dated orders.")
        return
    first, last = pd.Timestamp(bounds["first"]), pd.Timestamp(bounds["last"])

    report.write(
        "\nWeeks run Monday to Sunday. The period range is the first to last order date of ANY "
        "status, so a completed-only trend can start or end with empty periods."
        "\ndays_covered = days of the period inside that range. partial_period = yes marks a period "
        "cut by the range: compare its *_per_day columns, never its totals, with full periods."
    )
    for label, where in SCOPES:
        daily = daily_sales(conn, where)
        if daily.empty:
            report.write(f"\nTrends - {label}: no dated orders.")
            continue
        report.table(f"Monthly trend - {label}", period_trend(daily, "M", first, last))
        report.table(f"Weekly trend - {label}", period_trend(daily, "W", first, last))


def sales_history(conn):
    """Measures of completed-sales history used by the readiness assessment."""
    facts = {
        "orders": 0, "first": None, "last": None, "complete_weeks": 0, "full_months": 0,
        "empty_months": 0, "days_with_sales_pct": 0.0, "products_sold": 0,
        "forecastable": 0, "some_history": 0, "median_active_week_pct": 0.0,
        "linked_pct": 0.0, "repeat_buyers": 0, "linked_buyers": 0, "customer_link": None,
    }
    daily = daily_sales(conn, f"WHERE {IS_COMPLETED}")
    facts["orders"] = int(daily["orders"].sum()) if not daily.empty else 0
    if daily.empty:
        return facts

    first, last = daily["date"].min(), daily["date"].max()
    facts["first"], facts["last"] = first.date(), last.date()
    week_start, week_end, facts["complete_weeks"] = complete_week_bounds(first, last)
    facts["days_with_sales_pct"] = pct(len(daily), (last - first).days + 1)

    months = period_trend(daily, "M", first, last)
    complete = months[months["partial_period"] == ""]
    facts["full_months"] = len(complete)
    facts["empty_months"] = int((complete["orders"] == 0).sum())

    lines = query(conn, f"""
        SELECT oi.product_id, o.order_date::date AS date
        {ITEMS_JOIN}
        WHERE {IS_COMPLETED} AND o.order_date IS NOT NULL
          AND oi.product_id IS NOT NULL AND oi.quantity > 0
    """)
    shares = []
    lines["date"] = pd.to_datetime(lines["date"])
    facts["products_sold"] = int(lines["product_id"].nunique())  # all completed sales
    # The weekly screen uses only whole Monday-Sunday weeks, so the partial first and last
    # weeks of the data never count as available weeks. Products with no sale inside those
    # weeks are not screened and therefore count as not meeting the forecasting rule.
    lines = lines[(lines["date"] >= week_start) & (lines["date"] <= week_end)].copy()
    if not lines.empty:
        lines["week"] = lines["date"].dt.to_period("W")  # W-SUN: Monday start
        end = week_end.to_period("W")
        for _, weeks in lines.groupby("product_id")["week"]:
            # Whole weeks from the product's first week with a sale to the last complete
            # week of the data, both inclusive. A product that started selling mid-week
            # still has that week counted as available.
            available = (end.start_time - weeks.min().start_time).days // 7 + 1
            active = weeks.nunique()
            shares.append(pct(active, available))
            facts["forecastable"] += int(available >= 52 and active / available >= 0.5)
            facts["some_history"] += int(available >= 26 and active >= 13)
    facts["median_active_week_pct"] = round(float(pd.Series(shares).median()), 2) if shares else 0.0

    # Customer linkage of completed orders. CUSTOMERS holds only unique, non-NULL keys, so
    # the join cannot multiply orders. Every completed order falls in exactly one bucket.
    link = query(conn, f"""
        SELECT COUNT(*) AS completed_orders,
               COUNT(*) FILTER (WHERE o.customer_id IS NULL) AS null_customer_id,
               COUNT(*) FILTER (WHERE o.customer_id IS NOT NULL
                                  AND c.customer_id IS NOT NULL) AS linked,
               COUNT(*) FILTER (WHERE o.customer_id IS NOT NULL AND c.customer_id IS NULL
                                  AND EXISTS (SELECT 1 FROM shared.customers x
                                              WHERE x.customer_id = o.customer_id))
                   AS duplicate_customer_key,
               COUNT(*) FILTER (WHERE o.customer_id IS NOT NULL AND c.customer_id IS NULL
                                  AND NOT EXISTS (SELECT 1 FROM shared.customers x
                                                  WHERE x.customer_id = o.customer_id))
                   AS customer_not_found
        FROM {ORDERS} o
        LEFT JOIN {CUSTOMERS} c ON c.customer_id = o.customer_id
        WHERE {IS_COMPLETED}
    """).iloc[0]
    facts["customer_link"] = {k: int(link[k]) for k in link.index}
    facts["linked_pct"] = pct(link["linked"], link["completed_orders"])

    # Buyers = distinct linked customers with a completed order.
    buyers = query(conn, f"""
        SELECT COUNT(*) AS linked_buyers,
               COUNT(*) FILTER (WHERE n >= 2) AS repeat_buyers
        FROM (
            SELECT o.customer_id, COUNT(*) AS n
            FROM {ORDERS} o
            JOIN {CUSTOMERS} c ON c.customer_id = o.customer_id
            WHERE {IS_COMPLETED}
            GROUP BY o.customer_id
        ) per_customer
    """).iloc[0]
    facts["linked_buyers"] = int(buyers["linked_buyers"])
    facts["repeat_buyers"] = int(buyers["repeat_buyers"])
    return facts


def readiness(conn, report, columns, facts):
    report.section("9. SALES CAPABILITY READINESS (based on COMPLETED orders)")

    h = sales_history(conn)
    quality = facts.get("quality")
    excluded = facts.get("excluded")
    failed_checks = facts.get("quality_failed") or []

    def key_risks(table):
        if excluded is None:
            return ["key reliability pre-check did not complete"]
        if excluded.get(table):
            return [f"{excluded[table]} row(s) of {table} excluded (NULL/duplicated key): "
                    "dependent metrics are incomplete"]
        return []

    def findings(areas, words=()):
        """Quality findings in the given areas, optionally filtered by wording."""
        if quality is None:
            return ["data quality checks did not complete"]
        return [
            f"{r['check']}: {r['count']}"
            for r in quality
            if r["count"] and r["area"] in areas
            and (not words or any(w in r["check"] for w in words))
        ]

    sales_risks = (
        key_risks("sales.orders")
        + (["%d data quality check(s) could not run" % len(failed_checks)] if failed_checks else [])
        + findings({"duplicate"}, ["sales.orders", "sales.order_items"])
        + findings({"orphan"}, ["sales.order_items.order_id"])
        + findings({"value"})
    )
    date_risks = findings({"date"}) + findings({"null"}, ["order_date", "order_status"])
    product_risks = (
        key_risks("shared.products")
        + findings({"duplicate"}, ["shared.products"])
        + findings({"orphan"}, ["order_items.product_id"])
        + findings({"null"}, ["order_items.product_id", "category"])
    )
    customer_risks = (
        key_risks("shared.customers")
        + findings({"duplicate"}, ["shared.customers"])
        + findings({"orphan", "null"}, ["customer_id", "customer_segment"])
    )

    coverage_range = f"{h['first']} to {h['last']}" if h["first"] else "none"
    history = (
        f"completed sales {coverage_range}; {h['full_months']} complete months "
        f"({h['empty_months']} with no sales); sales on {h['days_with_sales_pct']}% of days"
    )
    base = f"{h['orders']} completed dated orders; {history}"
    has_sales = h["orders"] > 0

    def level(ready, partial):
        return "Ready" if ready else "Partially Ready" if partial else "Not Ready"

    def assess(name, status, required, available, missing, risks, extra, screen=False):
        if status == "Ready" and risks:
            status = "Partially Ready"
        if screen:
            status += " (heuristic screen only)"
        report.write(f"\n{name}: {status.upper()}")
        report.write(f"  Required data:           {required}")
        report.write(f"  Available data:          {available}")
        report.write(f"  Missing data:            {missing}")
        report.write(f"  Data quality risks:      {'; '.join(risks) if risks else 'none found by these checks'}")
        report.write(f"  Additional requirements: {extra}")
        if screen:
            report.write("  Backtesting:             REQUIRED. This result looks at history length "
                         "and data quality only; it says nothing about forecast accuracy.")
        return {"capability": name, "status": status}

    report.write(
        "\nAll thresholds below are HEURISTIC SCREENING RULES chosen for this assessment. They are"
        "\nnot validated and not guarantees. Enough history does NOT mean forecasts or seasonal"
        "\npatterns will be accurate: proper time-based backtesting (rolling-origin evaluation"
        "\nagainst naive and seasonal-naive baselines) is still required before relying on"
        "\ncapability 7 or 8."
        "\nA capability with a relevant quality finding is capped at Partially Ready."
    )
    link = h["customer_link"]
    report.write(
        "\nCustomer linkage metric (completed orders):"
        "\n  linked_pct = completed orders whose customer_id is NOT NULL and matches exactly ONE row"
        "\n               in shared.customers / all completed orders * 100"
        "\n  Orders with a NULL customer_id, an unknown customer_id, or a customer_id that appears"
        "\n  more than once in shared.customers are NOT linked. Repeat buyers are linked customers"
        "\n  with 2 or more completed orders (section 6 differs: it counts any non-NULL customer_id)."
    )
    if link:
        report.table("Completed orders by customer link", pd.DataFrame([link]))
    else:
        report.write("No completed orders, so no customer linkage to report.")
    channel = "available" if find_dimension(columns, "channel") else "no channel column"
    region = "available" if find_dimension(columns, "region") else "no region column"
    summary = []

    summary.append(assess(
        "1. Sales Performance Analysis",
        level(has_sales, False),
        "completed orders, lines, quantity, price, discount",
        f"{base}; channel {channel}; region {region}",
        "returns/refunds, sales targets (not in the profiled tables)",
        sales_risks + date_risks,
        "agree which statuses count as a sale",
    ))
    summary.append(assess(
        "2. Revenue Trends Analysis",
        level(h["full_months"] >= 12, h["full_months"] >= 3),
        "dated revenue; at least 12 complete months (3 for partial)",
        history,
        "refund dates and amounts",
        sales_risks + date_risks,
        "exclude partial months from comparisons",
    ))
    summary.append(assess(
        "3. Product Performance Analysis",
        level(h["products_sold"] > 0, False),
        "order lines linked to products; price; category",
        f"{h['products_sold']} products with completed sales",
        "historical product cost is not in the profiled tables (needed for margin)",
        sales_risks + product_risks,
        "use unit_price for history, not the current selling_price",
    ))
    summary.append(assess(
        "4. Best & Low-Selling Products",
        level(h["products_sold"] >= 2, h["products_sold"] == 1),
        "units and revenue per product; catalogue including unsold products",
        f"{h['products_sold']} products with completed sales",
        "product launch dates and stock availability",
        sales_risks + product_risks,
        "new or out-of-stock products should not be read as low demand",
    ))
    summary.append(assess(
        "5. Sales Growth Analysis",
        level(h["full_months"] >= 13, h["full_months"] >= 2),
        "13 complete months for year-over-year (2 for month-over-month)",
        history,
        "earlier history if fewer than 13 months",
        sales_risks + date_risks,
        "define the growth periods and how to treat a zero base",
    ))
    summary.append(assess(
        "6. Customer Purchase Analysis",
        level(h["linked_pct"] >= 95 and h["repeat_buyers"] > 0, h["linked_pct"] > 0),
        "completed orders linked to a customer (heuristic: 95% or more); repeat buyers",
        f"{h['linked_pct']}% of completed orders linked (see linkage table); "
        f"{h['repeat_buyers']} of {h['linked_buyers']} linked buyers bought 2+ times",
        "orders without a usable customer link" if h["linked_pct"] < 100
        else "none for basic analysis",
        sales_risks + customer_risks,
        "report aggregates only; keep personal fields out of agent outputs",
    ))
    summary.append(assess(
        "7. Demand Forecasting per Product",
        level(
            h["complete_weeks"] >= 104 and h["products_sold"] > 0
            and h["forecastable"] >= 0.8 * h["products_sold"],
            h["some_history"] > 0,
        ),
        "heuristic screen: 104+ complete Monday-Sunday weeks overall; 80% of sold products with 52+ weeks since "
        "first sale and sales in 50%+ of those weeks",
        f"{h['complete_weeks']} complete Mon-Sun weeks; {h['forecastable']} of {h['products_sold']} products meet "
        f"the product rule; {h['some_history']} have 26+ weeks and 13+ selling weeks; "
        f"median selling-week share {h['median_active_week_pct']}%",
        "stock-outs, promotions and holiday calendar are not in the profiled tables",
        sales_risks + date_risks + product_risks,
        "time-based backtest against simple baselines; sales during stock-outs understate demand",
        screen=True,
    ))
    summary.append(assess(
        "8. Sales Trend & Seasonality Analysis",
        level(h["full_months"] >= 24 and h["empty_months"] == 0, h["full_months"] >= 12),
        "heuristic screen: 24+ complete months with no empty month (12 allows only a first look)",
        history,
        "holiday/promotion calendar",
        sales_risks + date_risks,
        "confirm whether the data is synthetic (the README describes a synthetic "
        "generator); generated patterns do not show real seasonality; backtest any seasonal model",
        screen=True,
    ))

    report.table("Summary", pd.DataFrame(summary))


def run_report(conn, report):
    """Verify the session, then run each section in its own savepoint.

    Returns the list of failed parts. A SafetyError stops everything.
    """
    failed = []
    verify_session(conn, report)

    columns = {}
    for table in TABLES:
        try:
            with conn.begin_nested():
                columns[table] = column_names(conn, table)
        except SafetyError:
            raise
        except Exception as error:  # reported, then the other tables are tried
            columns[table] = []
            failed.append(f"reading columns of {table}")
            report.write(f"ERROR reading columns of {table}: {describe_error(error)}")

    facts = {}
    sections = [
        ("key reliability pre-check", key_precheck, (columns, facts)),
        ("database overview", database_overview, (columns,)),
        ("time coverage", time_coverage, ()),
        ("order status", status_analysis, ()),
        ("revenue", revenue_analysis, ()),
        ("products", product_analysis, ()),
        ("customers", customer_analysis, (columns,)),
        ("data quality", data_quality, (columns, facts)),
        ("sales dimensions", sales_dimensions, (columns,)),
        ("readiness", readiness, (columns, facts)),
    ]
    for name, function, arguments in sections:
        try:
            with conn.begin_nested():
                problems = function(conn, report, *arguments)
            if problems:
                failed.extend(problems)
        except SafetyError:
            raise
        except Exception as error:  # reported, then the other sections run
            failed.append(name)
            report.write(f"\nERROR in section '{name}': {describe_error(error)}")
    return failed


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    report = Report()
    failed = []

    try:
        engine = get_db_engine()
        # One read-only REPEATABLE READ transaction: all sections see the same snapshot.
        connection = engine.connect().execution_options(
            isolation_level="REPEATABLE READ", postgresql_readonly=True
        )
        with connection as conn:
            failed = run_report(conn, report)
    except SafetyError as error:
        report.write(f"\nSTOPPED: {error}")
        failed = ["safety check"]
    except Exception as error:
        # Only the error type is printed: the full message can contain the host or user name.
        report.write(
            f"ERROR: could not run the profile ({type(error).__name__}). "
            "Check DATABASE_URL in .env and that the database is reachable."
        )
        failed = ["connection"]

    if failed:
        report.write(f"\nINCOMPLETE REPORT. Failed: {', '.join(failed)}")
    try:
        report.save(REPORT_PATH)
        print(f"\nReport saved to {REPORT_PATH}")
    except OSError as error:
        print(f"\nERROR: could not save {REPORT_PATH} ({type(error).__name__})", file=sys.stderr)
        failed.append("saving the report")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())