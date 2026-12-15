from typing import Any, Optional
import pandas as pd


def _col_sum(df: pd.DataFrame, col: str) -> float:
    return float(df[col].sum()) if col in df.columns else 0.0


def compute_financial_metrics(
    df: pd.DataFrame,
    budgets_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Compute comprehensive P&L, budget variance, product profitability, and trends."""
    if df.empty:
        return {
            "period": {},
            "pnl": {},
            "budget_analysis": {},
            "product_profitability": [],
            "monthly_trends": [],
            "anomalies": ["No financial records found for the requested filters."],
        }

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])

    # Ensure optional columns exist safely
    for optional_col in [
        "packaging_cost",
        "other_operating_cost",
        "discounts",
        "shipping_cost",
        "operational_cost",
        "marketing_cost",
        "product_cost",
    ]:
        if optional_col not in work.columns:
            work[optional_col] = 0.0

    total_revenue = _col_sum(work, "revenue")
    total_discounts = _col_sum(work, "discounts")
    gross_revenue = (
        _col_sum(work, "gross_revenue")
        if "gross_revenue" in work.columns
        else total_revenue + total_discounts
    )

    total_cogs = _col_sum(work, "product_cost")
    total_shipping = _col_sum(work, "shipping_cost")
    total_packaging = _col_sum(work, "packaging_cost")
    total_operational = _col_sum(work, "operational_cost")
    total_other_op = _col_sum(work, "other_operating_cost")
    total_marketing = _col_sum(work, "marketing_cost")

    total_expenses = round(
        total_cogs
        + total_shipping
        + total_packaging
        + total_operational
        + total_other_op
        + total_marketing,
        2,
    )
    gross_profit = round(total_revenue - total_cogs, 2)
    net_profit = round(total_revenue - total_expenses, 2)

    gross_margin_pct = round((gross_profit / total_revenue) * 100, 2) if total_revenue > 0 else 0.0
    net_margin_pct = round((net_profit / total_revenue) * 100, 2) if total_revenue > 0 else 0.0
    discount_rate_pct = round((total_discounts / gross_revenue) * 100, 2) if gross_revenue > 0 else 0.0

    # Row-level net profit for product & monthly breakdowns
    work["row_expenses"] = (
        work["product_cost"]
        + work["shipping_cost"]
        + work["packaging_cost"]
        + work["operational_cost"]
        + work["other_operating_cost"]
        + work["marketing_cost"]
    )
    work["row_net_profit"] = work["revenue"] - work["row_expenses"]

    # Departmental budget variance (from finance.budgets)
    budget_analysis: dict[str, Any] = {}
    if budgets_df is not None and not budgets_df.empty:
        dept_allocated = budgets_df.groupby("department")["allocated_amount"].sum().to_dict()
        dept_actual = {
            "Marketing": round(total_marketing, 2),
            "Logistics": round(total_shipping + total_packaging, 2),
            "Operations": round(total_operational + total_other_op, 2),
            "Procurement": round(total_cogs, 2),
        }
        departments_breakdown = {}
        total_allocated = 0.0
        total_tracked_spend = 0.0

        for dept, allocated in dept_allocated.items():
            allocated_val = round(float(allocated), 2)
            actual_val = round(float(dept_actual.get(dept, 0.0)), 2)
            variance = round(allocated_val - actual_val, 2)
            util_pct = round((actual_val / allocated_val) * 100, 2) if allocated_val > 0 else 0.0
            departments_breakdown[dept] = {
                "allocated": allocated_val,
                "actual": actual_val,
                "variance": variance,
                "utilization_pct": util_pct,
                "status": "over_budget" if variance < 0 else "within_budget",
            }
            total_allocated += allocated_val
            total_tracked_spend += actual_val

        budget_analysis = {
            "total_allocated": round(total_allocated, 2),
            "total_actual_spend": round(total_tracked_spend, 2),
            "total_variance": round(total_allocated - total_tracked_spend, 2),
            "overall_utilization_pct": round((total_tracked_spend / total_allocated) * 100, 2)
            if total_allocated > 0
            else 0.0,
            "by_department": departments_breakdown,
        }
    elif "budget" in work.columns:
        total_budget = round(float(work["budget"].sum()), 2)
        budget_analysis = {
            "total_allocated": total_budget,
            "total_actual_spend": total_expenses,
            "total_variance": round(total_budget - total_expenses, 2),
        }

    # Product profitability breakdown
    group_cols = ["product_id"]
    if "product_name" in work.columns:
        group_cols.append("product_name")
    if "category" in work.columns:
        group_cols.append("category")

    prod_agg = (
        work.groupby(group_cols, as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            cogs=("product_cost", "sum"),
            total_expenses=("row_expenses", "sum"),
            net_profit=("row_net_profit", "sum"),
            units_sold=("units_sold", "sum") if "units_sold" in work.columns else ("revenue", "count"),
        )
        .sort_values("net_profit", ascending=False)
    )
    prod_agg["net_margin_pct"] = prod_agg.apply(
        lambda r: round((r["net_profit"] / r["revenue"]) * 100, 2) if r["revenue"] > 0 else 0.0,
        axis=1,
    )
    for col in ["revenue", "cogs", "total_expenses", "net_profit"]:
        prod_agg[col] = prod_agg[col].round(2)

    product_profitability = prod_agg.to_dict(orient="records")

    # Monthly P&L trends
    work["month"] = work["date"].dt.to_period("M").astype(str)
    monthly_agg = (
        work.groupby("month", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            expenses=("row_expenses", "sum"),
            net_profit=("row_net_profit", "sum"),
            discounts=("discounts", "sum"),
        )
        .sort_values("month")
    )
    monthly_agg["net_margin_pct"] = monthly_agg.apply(
        lambda r: round((r["net_profit"] / r["revenue"]) * 100, 2) if r["revenue"] > 0 else 0.0,
        axis=1,
    )
    for col in ["revenue", "expenses", "net_profit", "discounts"]:
        monthly_agg[col] = monthly_agg[col].round(2)

    monthly_trends = monthly_agg.to_dict(orient="records")

    # Financial anomalies & risk signals
    anomalies: list[str] = []
    if net_margin_pct < 10.0:
        anomalies.append(f"Low overall net profit margin ({net_margin_pct}%).")
    if discount_rate_pct > 12.0:
        anomalies.append(f"Elevated promotional discount rate ({discount_rate_pct}% of gross revenue).")

    loss_products = [p for p in product_profitability if p["net_profit"] < 0]
    if loss_products:
        anomalies.append(f"{len(loss_products)} product(s) recorded negative net profit.")

    over_budget_depts = [
        d for d, info in budget_analysis.get("by_department", {}).items() if info["variance"] < 0
    ]
    if over_budget_depts:
        anomalies.append(f"Budget overrun detected in department(s): {', '.join(over_budget_depts)}.")

    return {
        "period": {
            "start_date": work["date"].min().strftime("%Y-%m-%d"),
            "end_date": work["date"].max().strftime("%Y-%m-%d"),
            "records_analyzed": int(len(work)),
            "unique_products": int(work["product_id"].nunique()),
        },
        "pnl": {
            "gross_revenue": round(gross_revenue, 2),
            "total_discounts": round(total_discounts, 2),
            "discount_rate_pct": discount_rate_pct,
            "total_revenue": round(total_revenue, 2),
            "total_cogs": round(total_cogs, 2),
            "total_shipping_cost": round(total_shipping, 2),
            "total_packaging_cost": round(total_packaging, 2),
            "total_operational_cost": round(total_operational, 2),
            "total_other_operating_cost": round(total_other_op, 2),
            "total_marketing_cost": round(total_marketing, 2),
            "total_expenses": total_expenses,
            "gross_profit": gross_profit,
            "gross_margin_pct": gross_margin_pct,
            "net_profit": net_profit,
            "net_margin_pct": net_margin_pct,
        },
        "budget_analysis": budget_analysis,
        "product_profitability": product_profitability,
        "monthly_trends": monthly_trends,
        "anomalies": anomalies,
    }