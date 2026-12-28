import json
from typing import Any, Callable, Optional

from app.agents.finance.analytics import (
    compare_financial_periods,
    compute_financial_metrics,
    resolve_date_range,
    simulate_financial_scenario,
)
from app.data.sources.finance_loader import (
    fetch_inventory_valuation_snapshot,
    fetch_purchase_orders_summary,
    fetch_table_date_coverage,
    load_budgets_dataframe,
    load_finance_dataframe,
)


FINANCE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_pnl_and_trends",
            "description": (
                "Fetch real P&L summary (gross revenue, discounts, refunds, net revenue, COGS, "
                "shipping, packaging, operations, marketing spend, gross/net profit & margins), "
                "monthly trends, expense trends, cost coverage, per-table data coverage, "
                "next-month run-rate projection, and detected anomalies."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "Start date in YYYY-MM-DD format"},
                    "end_date": {"type": "string", "description": "End date in YYYY-MM-DD format"},
                    "product_id": {"type": "string", "description": "Optional product ID e.g. PROD_001"},
                    "category": {"type": "string", "description": "Optional product category"},
                    "allocation_method": {
                        "type": "string",
                        "enum": ["revenue", "units", "orders", "equal"],
                        "description": "Overhead/ad allocation basis across products (default: 'revenue').",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_budget_variance",
            "description": (
                "Compare temporally prorated departmental budgets against actual spending "
                "(Marketing, Logistics, Operations, and Procurement via supplier Purchase Orders). "
                "In CSV mode, aggregates the CSV 'budget' column (by 'department' if present, "
                "otherwise company total). Flags overlapping periods and unavailable departments."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "Start date in YYYY-MM-DD format"},
                    "end_date": {"type": "string", "description": "End date in YYYY-MM-DD format"},
                    "department": {
                        "type": "string",
                        "description": "Optional department: Marketing, Logistics, Operations, or Procurement",
                    },
                    "procurement_spend_basis": {
                        "type": "string",
                        "enum": ["received", "ordered"],
                        "description": "Procurement actual basis from POs: 'received' (default) or 'ordered'.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product_profitability",
            "description": (
                "Rank products by net profit and net margin, returning top performers, bottom "
                "performers, loss-making products, and per-product COGS verification flags."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "Start date in YYYY-MM-DD format"},
                    "end_date": {"type": "string", "description": "End date in YYYY-MM-DD format"},
                    "category": {"type": "string", "description": "Optional product category"},
                    "top_n": {"type": "integer", "description": "Number of top/bottom products (default 5, min 1)"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_two_periods",
            "description": (
                "Compare financial performance (revenue, expenses, net profit, margins) between "
                "Period A (baseline) and Period B (target) using real financial data."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "period_a_start": {"type": "string", "description": "Baseline start YYYY-MM-DD"},
                    "period_a_end": {"type": "string", "description": "Baseline end YYYY-MM-DD"},
                    "period_b_start": {"type": "string", "description": "Target start YYYY-MM-DD"},
                    "period_b_end": {"type": "string", "description": "Target end YYYY-MM-DD"},
                    "product_id": {"type": "string", "description": "Optional product ID"},
                    "category": {"type": "string", "description": "Optional product category"},
                },
                "required": ["period_a_start", "period_a_end", "period_b_start", "period_b_end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_what_if_simulation",
            "description": (
                "Simulate financial impact and profitability/departmental-budget feasibility "
                "(NOT a cash-flow liquidity forecast). Supply AT MOST ONE discount parameter per call, "
                "do NOT mix revenue_change_pct with price/volume levers, use procurement_change_pct "
                "for independent supplier PO changes, and keep all percentage reductions >= -100."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "Start date in YYYY-MM-DD format"},
                    "end_date": {"type": "string", "description": "End date in YYYY-MM-DD format"},
                    "product_id": {"type": "string", "description": "Optional product ID"},
                    "category": {"type": "string", "description": "Optional product category"},
                    "revenue_change_pct": {
                        "type": "number",
                        "description": "Direct % change in gross revenue (>= -100; do not mix with price/volume levers)",
                    },
                    "price_change_pct": {
                        "type": "number",
                        "description": "% change in unit selling price (>= -100; do not mix with revenue_change_pct)",
                    },
                    "volume_change_pct": {
                        "type": "number",
                        "description": "% change in units sold (>= -100; scales variable costs: COGS, shipping, packaging)",
                    },
                    "discount_change_pct": {
                        "type": "number",
                        "description": "Relative % change to existing discount EGP amount (mutually exclusive with other discount params)",
                    },
                    "target_discount_rate_pct": {
                        "type": "number",
                        "description": "Flat discount rate % (0-100) on gross revenue (mutually exclusive with other discount params)",
                    },
                    "discount_rate_delta_pts": {
                        "type": "number",
                        "description": "Percentage-point shift in discount rate (mutually exclusive with other discount params)",
                    },
                    "cogs_change_pct": {"type": "number", "description": "Percentage change in unit product cost (>= -100)"},
                    "shipping_change_pct": {"type": "number", "description": "Percentage change in shipping cost (>= -100)"},
                    "packaging_change_pct": {"type": "number", "description": "Percentage change in packaging cost (>= -100)"},
                    "marketing_change_pct": {"type": "number", "description": "Percentage change in ad spend (>= -100)"},
                    "operational_change_pct": {"type": "number", "description": "Percentage change in overhead (>= -100)"},
                    "procurement_change_pct": {
                        "type": "number",
                        "description": "Independent % change in Procurement PO spend (>= -100; held constant if omitted)",
                    },
                    "target_min_margin_pct": {
                        "type": "number",
                        "description": "Minimum net margin % required to be considered margin_healthy (default 10.0)",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_inventory_financial_exposure",
            "description": (
                "Evaluate tied-up capital in current inventory stock (on_hand_quantity * unit COGS) "
                "and supplier purchase order commitments."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "as_of_date": {"type": "string", "description": "Snapshot date YYYY-MM-DD"},
                    "start_date": {"type": "string", "description": "PO start date YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "PO end date YYYY-MM-DD"},
                    "product_id": {"type": "string", "description": "Optional product ID"},
                },
                "required": [],
            },
        },
    },
]


def build_finance_tool_executor(
    execution_metrics: dict[str, Any],
    csv_path: Optional[str] = None,
    default_start_date: Optional[str] = None,
    default_end_date: Optional[str] = None,
    default_allocation_method: str = "revenue",
) -> dict[str, Callable[..., str]]:
    """
    Create a dictionary mapping tool names to Python callables that record exact
    numerical outputs into `execution_metrics` while respecting consistent CSV mode,
    unified default date resolution, and multi-call history (preventing overwrites).
    """
    cached_table_coverage: dict[str, Any] = {"loaded": False, "value": None}

    def _effective_dates(
        start_date: Optional[str], end_date: Optional[str]
    ) -> tuple[str, str]:
        eff_start, eff_end, _ = resolve_date_range(
            start_date=start_date,
            end_date=end_date,
            default_start=default_start_date,
            default_end=default_end_date,
        )
        return eff_start, eff_end

    def _get_table_coverage():
        if csv_path:
            return None
        if not cached_table_coverage["loaded"]:
            cached_table_coverage["loaded"] = True
            try:
                cached_table_coverage["value"] = fetch_table_date_coverage()
            except Exception:
                cached_table_coverage["value"] = None
        return cached_table_coverage["value"]

    def _load_filtered_df(
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        product_id: Optional[str] = None,
        category: Optional[str] = None,
        allocation_method: Optional[str] = None,
    ):
        method = allocation_method or default_allocation_method
        df = load_finance_dataframe(
            csv_path=csv_path,
            start_date=start_date,
            end_date=end_date,
            product_id=product_id,
            allocation_method=method,  # type: ignore[arg-type]
        )
        if category and not df.empty and "category" in df.columns:
            norm_cat = category.strip().lower()
            df = df[df["category"].astype(str).str.strip().str.lower() == norm_cat]
        return df

    def _safe_load_po_df(start_date: str, end_date: str):
        if csv_path:
            return None
        try:
            return fetch_purchase_orders_summary(start_date=start_date, end_date=end_date)
        except Exception:
            return None

    def get_pnl_and_trends(
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        product_id: Optional[str] = None,
        category: Optional[str] = None,
        allocation_method: Optional[str] = None,
    ) -> str:
        eff_start, eff_end = _effective_dates(start_date, end_date)
        df = _load_filtered_df(eff_start, eff_end, product_id, category, allocation_method)
        budgets_df = (
            None
            if csv_path
            else load_budgets_dataframe(start_date=eff_start, end_date=eff_end)
        )
        po_df = _safe_load_po_df(eff_start, eff_end)
        analysis = compute_financial_metrics(
            df,
            budgets_df=budgets_df,
            po_df=po_df,
            table_coverage=_get_table_coverage(),
            query_start_date=eff_start,
            query_end_date=eff_end,
        )

        result = {
            "scope": {
                "start_date": eff_start,
                "end_date": eff_end,
                "product_id": product_id,
                "category": category,
                "allocation_method": allocation_method or default_allocation_method,
            },
            "requested_period": {"start_date": eff_start, "end_date": eff_end},
            "period": analysis["period"],
            "pnl": analysis["pnl"],
            "monthly_trends": analysis["monthly_trends"],
            "expense_trends": analysis["expense_trends"],
            "next_month_projection": analysis["next_month_projection"],
            "cost_coverage": analysis["cost_coverage"],
            "data_coverage": analysis["data_coverage"],
            "data_quality": analysis["data_quality"],
            "anomalies": analysis["anomalies"],
        }

        # Preserve full history for multi-call queries (e.g. comparing two products/categories)
        execution_metrics.setdefault("pnl_runs", []).append(result)

        # Keep latest values for backward compatibility
        execution_metrics["pnl"] = analysis["pnl"]
        execution_metrics["period"] = analysis["period"]
        execution_metrics["monthly_trends"] = analysis["monthly_trends"]
        execution_metrics["expense_trends"] = analysis["expense_trends"]
        execution_metrics["next_month_projection"] = analysis["next_month_projection"]
        execution_metrics["cost_coverage"] = analysis["cost_coverage"]
        execution_metrics["data_coverage"] = analysis["data_coverage"]
        execution_metrics["data_quality"] = analysis["data_quality"]
        execution_metrics["anomalies"] = analysis["anomalies"]
        execution_metrics["structured_data"] = analysis["structured_data"]
        return json.dumps(result, default=str)

    def get_budget_variance(
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        department: Optional[str] = None,
        procurement_spend_basis: str = "received",
    ) -> str:
        eff_start, eff_end = _effective_dates(start_date, end_date)
        basis = "ordered" if procurement_spend_basis == "ordered" else "received"
        df = _load_filtered_df(start_date=eff_start, end_date=eff_end)

        budgets_df = (
            None
            if csv_path
            else load_budgets_dataframe(
                start_date=eff_start,
                end_date=eff_end,
                department=department,
            )
        )
        po_df = _safe_load_po_df(eff_start, eff_end)
        analysis = compute_financial_metrics(
            df,
            budgets_df=budgets_df,
            po_df=po_df,
            procurement_spend_basis=basis,
            department_filter=department if csv_path else None,
            table_coverage=_get_table_coverage(),
            query_start_date=eff_start,
            query_end_date=eff_end,
        )
        budget_info = analysis["budget_analysis"]
        if csv_path and not budget_info:
            budget_info = {"error": "No 'budget' column found in the provided CSV file."}

        # Preserve full history for multi-department / multi-period calls
        execution_metrics.setdefault("budget_analyses", []).append(
            {
                "scope": {
                    "start_date": eff_start,
                    "end_date": eff_end,
                    "department": department,
                    "procurement_spend_basis": basis,
                },
                "result": budget_info,
            }
        )

        # Keep latest value for backward compatibility
        execution_metrics["budget_analysis"] = budget_info
        execution_metrics.setdefault("data_coverage", analysis["data_coverage"])
        if "structured_data" not in execution_metrics:
            execution_metrics["structured_data"] = analysis["structured_data"]
        else:
            existing_depts = execution_metrics["structured_data"].get("department_budgets", [])
            new_depts = analysis["structured_data"].get("department_budgets", [])
            if isinstance(existing_depts, list) and isinstance(new_depts, list):
                merged_by_dept = {
                    item["department"]: item
                    for item in existing_depts
                    if isinstance(item, dict) and "department" in item
                }
                for item in new_depts:
                    if isinstance(item, dict) and "department" in item:
                        merged_by_dept[item["department"]] = item
                execution_metrics["structured_data"]["department_budgets"] = list(
                    merged_by_dept.values()
                )
            else:
                execution_metrics["structured_data"]["department_budgets"] = new_depts
        return json.dumps(budget_info, default=str)

    def get_product_profitability(
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        top_n: int = 5,
    ) -> str:
        eff_start, eff_end = _effective_dates(start_date, end_date)
        safe_top_n = max(1, int(top_n))
        df = _load_filtered_df(start_date=eff_start, end_date=eff_end, category=category)
        analysis = compute_financial_metrics(
            df,
            table_coverage=_get_table_coverage(),
            query_start_date=eff_start,
            query_end_date=eff_end,
        )
        products = analysis["product_profitability"]
        loss_makers = [p for p in products if p["net_profit"] < 0]
        result = {
            "scope": {
                "start_date": eff_start,
                "end_date": eff_end,
                "category": category,
                "top_n": safe_top_n,
            },
            "requested_period": {"start_date": eff_start, "end_date": eff_end},
            "total_products_analyzed": len(products),
            "top_products": products[:safe_top_n],
            "bottom_products": products[-safe_top_n:] if products else [],
            "loss_making_products": loss_makers,
            "cost_coverage": analysis["cost_coverage"],
            "data_coverage": analysis["data_coverage"],
            "data_quality": analysis["data_quality"],
        }

        # Preserve full history for multi-category calls
        execution_metrics.setdefault("product_profitability_runs", []).append(result)

        # Keep latest values for backward compatibility
        execution_metrics["top_products"] = result["top_products"]
        execution_metrics["bottom_products"] = result["bottom_products"]
        execution_metrics["loss_making_products"] = loss_makers
        execution_metrics.setdefault("cost_coverage", analysis["cost_coverage"])
        execution_metrics.setdefault("data_coverage", analysis["data_coverage"])
        execution_metrics.setdefault("data_quality", analysis["data_quality"])
        if "structured_data" not in execution_metrics:
            execution_metrics["structured_data"] = analysis["structured_data"]
        return json.dumps(result, default=str)

    def compare_two_periods(
        period_a_start: str,
        period_a_end: str,
        period_b_start: str,
        period_b_end: str,
        product_id: Optional[str] = None,
        category: Optional[str] = None,
    ) -> str:
        df_a = _load_filtered_df(period_a_start, period_a_end, product_id, category)
        df_b = _load_filtered_df(period_b_start, period_b_end, product_id, category)
        comparison = compare_financial_periods(df_a, df_b)

        # Preserve full history for multiple period comparisons
        execution_metrics.setdefault("period_comparisons", []).append(
            {
                "scope": {
                    "period_a": {"start_date": period_a_start, "end_date": period_a_end},
                    "period_b": {"start_date": period_b_start, "end_date": period_b_end},
                    "product_id": product_id,
                    "category": category,
                },
                "result": comparison,
            }
        )

        # Keep latest value for backward compatibility
        execution_metrics["period_comparison"] = comparison
        return json.dumps(comparison, default=str)

    def run_what_if_simulation(
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        product_id: Optional[str] = None,
        category: Optional[str] = None,
        revenue_change_pct: float = 0.0,
        price_change_pct: float = 0.0,
        volume_change_pct: float = 0.0,
        discount_change_pct: Optional[float] = None,
        target_discount_rate_pct: Optional[float] = None,
        discount_rate_delta_pts: Optional[float] = None,
        cogs_change_pct: float = 0.0,
        shipping_change_pct: float = 0.0,
        packaging_change_pct: float = 0.0,
        marketing_change_pct: float = 0.0,
        operational_change_pct: float = 0.0,
        procurement_change_pct: Optional[float] = None,
        target_min_margin_pct: float = 10.0,
    ) -> str:
        eff_start, eff_end = _effective_dates(start_date, end_date)
        df = _load_filtered_df(eff_start, eff_end, product_id, category)
        budgets_df = (
            None
            if csv_path
            else load_budgets_dataframe(start_date=eff_start, end_date=eff_end)
        )
        po_df = _safe_load_po_df(eff_start, eff_end)
        sim = simulate_financial_scenario(
            df=df,
            revenue_change_pct=float(revenue_change_pct or 0.0),
            price_change_pct=float(price_change_pct or 0.0),
            volume_change_pct=float(volume_change_pct or 0.0),
            discount_change_pct=float(discount_change_pct) if discount_change_pct is not None else None,
            target_discount_rate_pct=float(target_discount_rate_pct) if target_discount_rate_pct is not None else None,
            discount_rate_delta_pts=float(discount_rate_delta_pts) if discount_rate_delta_pts is not None else None,
            cogs_change_pct=float(cogs_change_pct or 0.0),
            shipping_change_pct=float(shipping_change_pct or 0.0),
            packaging_change_pct=float(packaging_change_pct or 0.0),
            marketing_change_pct=float(marketing_change_pct or 0.0),
            operational_change_pct=float(operational_change_pct or 0.0),
            procurement_change_pct=float(procurement_change_pct) if procurement_change_pct is not None else None,
            target_min_margin_pct=float(target_min_margin_pct if target_min_margin_pct is not None else 10.0),
            budgets_df=budgets_df,
            po_df=po_df,
            query_start_date=eff_start,
            query_end_date=eff_end,
        )

        # Preserve all simulated scenarios for multi-scenario comparison
        execution_metrics.setdefault("what_if_simulations", []).append(
            {
                "scope": {
                    "start_date": eff_start,
                    "end_date": eff_end,
                    "product_id": product_id,
                    "category": category,
                    "levers": {
                        "revenue_change_pct": revenue_change_pct,
                        "price_change_pct": price_change_pct,
                        "volume_change_pct": volume_change_pct,
                        "discount_change_pct": discount_change_pct,
                        "target_discount_rate_pct": target_discount_rate_pct,
                        "discount_rate_delta_pts": discount_rate_delta_pts,
                        "cogs_change_pct": cogs_change_pct,
                        "shipping_change_pct": shipping_change_pct,
                        "packaging_change_pct": packaging_change_pct,
                        "marketing_change_pct": marketing_change_pct,
                        "operational_change_pct": operational_change_pct,
                        "procurement_change_pct": procurement_change_pct,
                        "target_min_margin_pct": target_min_margin_pct,
                    },
                },
                "result": sim,
            }
        )

        # Keep latest value for backward compatibility
        execution_metrics["what_if_simulation"] = sim
        return json.dumps(sim, default=str)

    def get_inventory_financial_exposure(
        as_of_date: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        product_id: Optional[str] = None,
    ) -> str:
        if csv_path:
            result = {
                "error": "Inventory and purchase order exposure requires live PostgreSQL data and is unavailable in CSV-only mode."
            }
            execution_metrics.setdefault("inventory_financial_exposures", []).append(
                {
                    "scope": {
                        "as_of_date": as_of_date,
                        "start_date": start_date,
                        "end_date": end_date,
                        "product_id": product_id,
                    },
                    "result": result,
                }
            )
            execution_metrics["inventory_financial_exposure"] = result
            return json.dumps(result, default=str)

        eff_start, eff_end = _effective_dates(start_date, end_date)
        eff_as_of = as_of_date or eff_end

        inv_df = fetch_inventory_valuation_snapshot(
            as_of_date=eff_as_of, product_id=product_id
        )
        po_df = fetch_purchase_orders_summary(
            start_date=eff_start, end_date=eff_end, product_id=product_id
        )

        tied_up_capital = (
            round(float(inv_df["inventory_capital_egp"].sum()), 2)
            if not inv_df.empty
            else 0.0
        )
        po_ordered_total = (
            round(float(po_df["po_ordered_cost_egp"].sum()), 2)
            if not po_df.empty
            else 0.0
        )
        po_received_total = (
            round(float(po_df["po_received_cost_egp"].sum()), 2)
            if not po_df.empty
            else 0.0
        )

        top_capital_skus = []
        if not inv_df.empty:
            grouped = (
                inv_df.groupby(["product_id", "product_name"], as_index=False)
                .agg(
                    on_hand_quantity=("on_hand_quantity", "sum"),
                    inventory_capital_egp=("inventory_capital_egp", "sum"),
                )
                .sort_values("inventory_capital_egp", ascending=False)
            )
            grouped["inventory_capital_egp"] = grouped["inventory_capital_egp"].round(2)
            top_capital_skus = grouped.head(5).to_dict(orient="records")

        result = {
            "as_of_date": eff_as_of,
            "po_period": {"start_date": eff_start, "end_date": eff_end},
            "product_id": product_id,
            "tied_up_inventory_capital_egp": tied_up_capital,
            "unique_purchase_orders": int(po_df["purchase_order_id"].nunique())
            if not po_df.empty
            else 0,
            "purchase_orders_ordered_egp": po_ordered_total,
            "purchase_orders_received_egp": po_received_total,
            "top_capital_tied_skus": top_capital_skus,
        }

        # Preserve full history for multi-product / multi-date exposure checks
        execution_metrics.setdefault("inventory_financial_exposures", []).append(result)

        # Keep latest value for backward compatibility
        execution_metrics["inventory_financial_exposure"] = result
        return json.dumps(result, default=str)

    return {
        "get_pnl_and_trends": get_pnl_and_trends,
        "get_budget_variance": get_budget_variance,
        "get_product_profitability": get_product_profitability,
        "compare_two_periods": compare_two_periods,
        "run_what_if_simulation": run_what_if_simulation,
        "get_inventory_financial_exposure": get_inventory_financial_exposure,
    }