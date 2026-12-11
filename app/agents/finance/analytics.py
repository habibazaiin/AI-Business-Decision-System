from typing import Any, Optional
import pandas as pd


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived financial columns without mutating the original DataFrame."""
    data = df.copy()
    data["total_cost"] = (
        data["product_cost"]
        + data["shipping_cost"]
        + data["marketing_cost"]
        + data["operational_cost"]
    )
    data["net_profit"] = data["revenue"] - data["total_cost"]
    data["month"] = data["date"].dt.strftime("%Y-%m")
    return data


def revenue_analysis(df: pd.DataFrame) -> dict[str, Any]:
    data = _prepare_df(df)
    total_revenue = float(data["revenue"].sum())
    total_discounts = float(data["discounts"].sum())

    daily = data.groupby("date")["revenue"].sum()
    monthly = data.groupby("month")["revenue"].sum()

    best_month = str(monthly.idxmax()) if not monthly.empty else None
    worst_month = str(monthly.idxmin()) if not monthly.empty else None

    return {
        "total_revenue": round(total_revenue, 2),
        "total_discounts": round(total_discounts, 2),
        "avg_daily_revenue": round(float(daily.mean()), 2) if not daily.empty else 0.0,
        "monthly_revenue": {str(k): round(float(v), 2) for k, v in monthly.items()},
        "best_month": best_month,
        "worst_month": worst_month,
    }


def cost_analysis(df: pd.DataFrame) -> dict[str, Any]:
    data = _prepare_df(df)
    product_cost = float(data["product_cost"].sum())
    shipping_cost = float(data["shipping_cost"].sum())
    marketing_cost = float(data["marketing_cost"].sum())
    operational_cost = float(data["operational_cost"].sum())
    total_cost = product_cost + shipping_cost + marketing_cost + operational_cost

    def pct(val: float) -> float:
        return round((val / total_cost) * 100, 2) if total_cost > 0 else 0.0

    breakdown = {
        "product_cost": round(product_cost, 2),
        "shipping_cost": round(shipping_cost, 2),
        "marketing_cost": round(marketing_cost, 2),
        "operational_cost": round(operational_cost, 2),
    }
    largest_cost_driver = max(breakdown, key=breakdown.get) if total_cost > 0 else None

    return {
        "total_cost": round(total_cost, 2),
        "cost_breakdown": breakdown,
        "cost_share_pct": {
            "product_cost_pct": pct(product_cost),
            "shipping_cost_pct": pct(shipping_cost),
            "marketing_cost_pct": pct(marketing_cost),
            "operational_cost_pct": pct(operational_cost),
        },
        "largest_cost_driver": largest_cost_driver,
    }


def expense_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Detailed operating & non-COGS expense breakdown alongside total costs."""
    data = _prepare_df(df)
    base_costs = cost_analysis(data)
    non_cogs_expenses = float(
        data["shipping_cost"].sum()
        + data["marketing_cost"].sum()
        + data["operational_cost"].sum()
    )
    total_revenue = float(data["revenue"].sum())
    expense_to_revenue_ratio = (
        round((non_cogs_expenses / total_revenue) * 100, 2) if total_revenue > 0 else 0.0
    )

    monthly_expenses = (
        data.groupby("month")[["shipping_cost", "marketing_cost", "operational_cost"]]
        .sum()
        .sum(axis=1)
    )

    return {
        **base_costs,
        "non_cogs_expenses": round(non_cogs_expenses, 2),
        "expense_to_revenue_ratio_pct": expense_to_revenue_ratio,
        "monthly_non_cogs_expenses": {
            str(k): round(float(v), 2) for k, v in monthly_expenses.items()
        },
    }


def profit_margin_calculation(df: pd.DataFrame) -> dict[str, Any]:
    data = _prepare_df(df)
    total_revenue = float(data["revenue"].sum())
    total_product_cost = float(data["product_cost"].sum())
    total_cost = float(data["total_cost"].sum())

    gross_profit = total_revenue - total_product_cost
    net_profit = total_revenue - total_cost

    gross_margin_pct = (gross_profit / total_revenue) * 100 if total_revenue > 0 else 0.0
    net_margin_pct = (net_profit / total_revenue) * 100 if total_revenue > 0 else 0.0

    return {
        "total_revenue": round(total_revenue, 2),
        "total_cost": round(total_cost, 2),
        "gross_profit": round(gross_profit, 2),
        "gross_margin_pct": round(gross_margin_pct, 2),
        "net_profit": round(net_profit, 2),
        "net_profit_margin_pct": round(net_margin_pct, 2),
    }


def budget_monitoring(df: pd.DataFrame) -> dict[str, Any]:
    data = _prepare_df(df)
    monthly_summary = {}

    # Each month has a single monthly budget value repeated across rows
    for month, grp in data.groupby("month"):
        monthly_budget = float(grp["budget"].iloc[0])
        # Operating/marketing/shipping spend vs monthly budget
        actual_spend = float(
            grp["marketing_cost"].sum()
            + grp["shipping_cost"].sum()
            + grp["operational_cost"].sum()
        )
        total_outflow = float(grp["total_cost"].sum())
        utilization_pct = (actual_spend / monthly_budget) * 100 if monthly_budget > 0 else 0.0

        monthly_summary[str(month)] = {
            "budget": round(monthly_budget, 2),
            "operating_and_marketing_spend": round(actual_spend, 2),
            "total_cost_including_cogs": round(total_outflow, 2),
            "utilization_pct": round(utilization_pct, 2),
            "remaining_budget": round(monthly_budget - actual_spend, 2),
            "status": "over_budget" if actual_spend > monthly_budget else "within_budget",
        }

    total_budget = sum(v["budget"] for v in monthly_summary.values())
    total_spend = sum(v["operating_and_marketing_spend"] for v in monthly_summary.values())
    overall_utilization = (total_spend / total_budget) * 100 if total_budget > 0 else 0.0

    return {
        "total_budget": round(total_budget, 2),
        "total_operating_and_marketing_spend": round(total_spend, 2),
        "overall_utilization_pct": round(overall_utilization, 2),
        "monthly_budget_status": monthly_summary,
    }


def product_profitability_analysis(df: pd.DataFrame) -> dict[str, Any]:
    data = _prepare_df(df)
    grouped = (
        data.groupby("product_id")[["revenue", "total_cost", "net_profit", "discounts"]]
        .sum()
        .reset_index()
    )
    grouped["profit_margin_pct"] = grouped.apply(
        lambda r: round((r["net_profit"] / r["revenue"]) * 100, 2) if r["revenue"] > 0 else 0.0,
        axis=1,
    )
    grouped = grouped.sort_values(by="net_profit", ascending=False)

    products = [
        {
            "product_id": str(row["product_id"]),
            "revenue": round(float(row["revenue"]), 2),
            "total_cost": round(float(row["total_cost"]), 2),
            "net_profit": round(float(row["net_profit"]), 2),
            "profit_margin_pct": float(row["profit_margin_pct"]),
        }
        for _, row in grouped.iterrows()
    ]

    return {
        "products": products,
        "most_profitable_product": products[0]["product_id"] if products else None,
        "least_profitable_product": products[-1]["product_id"] if products else None,
    }


def financial_performance_comparison(df: pd.DataFrame) -> dict[str, Any]:
    data = _prepare_df(df)
    monthly = (
        data.groupby("month")[["revenue", "total_cost", "net_profit"]]
        .sum()
        .sort_index()
    )

    periods = []
    prev_rev: Optional[float] = None
    prev_profit: Optional[float] = None

    for month, row in monthly.iterrows():
        rev = float(row["revenue"])
        cost = float(row["total_cost"])
        profit = float(row["net_profit"])
        margin = (profit / rev) * 100 if rev > 0 else 0.0

        rev_growth = (
            round(((rev - prev_rev) / prev_rev) * 100, 2)
            if prev_rev is not None and prev_rev > 0
            else None
        )
        profit_growth = (
            round(((profit - prev_profit) / abs(prev_profit)) * 100, 2)
            if prev_profit is not None and prev_profit != 0
            else None
        )

        periods.append({
            "month": str(month),
            "revenue": round(rev, 2),
            "total_cost": round(cost, 2),
            "net_profit": round(profit, 2),
            "net_margin_pct": round(margin, 2),
            "revenue_mom_growth_pct": rev_growth,
            "profit_mom_growth_pct": profit_growth,
        })
        prev_rev = rev
        prev_profit = profit

    return {"monthly_comparison": periods}


def financial_feasibility_assessment(
    df: pd.DataFrame,
    constraints: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    constraints = constraints or {}
    margin_stats = profit_margin_calculation(df)
    budget_stats = budget_monitoring(df)

    # Extract optional budget cap from constraints if provided
    requested_budget = constraints.get("budget") or constraints.get("max_budget")
    latest_month_data = (
        list(budget_stats["monthly_budget_status"].values())[-1]
        if budget_stats["monthly_budget_status"]
        else None
    )

    available_headroom = (
        latest_month_data["remaining_budget"] if latest_month_data else 0.0
    )

    if requested_budget is not None:
        try:
            req_val = float(requested_budget)
            is_feasible = req_val <= available_headroom
            gap = round(available_headroom - req_val, 2)
        except (TypeError, ValueError):
            is_feasible = margin_stats["net_profit"] > 0
            gap = None
    else:
        is_feasible = margin_stats["net_profit"] > 0 and available_headroom >= 0
        gap = round(available_headroom, 2)

    return {
        "is_feasible": is_feasible,
        "net_profit_margin_pct": margin_stats["net_profit_margin_pct"],
        "latest_month_remaining_budget": round(available_headroom, 2),
        "requested_budget": requested_budget,
        "budget_gap": gap,
    }