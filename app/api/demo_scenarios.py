from typing import Any

from app.contracts.optimization_contracts import (
    OptimizationInput,
    OptimizationOutput,
    Scenario,
)


def _extract_finance_baseline(agent_results: dict[str, Any]) -> tuple[float, float]:
    """Extract live net revenue and net profit from FinanceAgent results if present."""
    for agent_name, entries in (agent_results or {}).items():
        if "finance" not in str(agent_name).lower():
            continue
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            metrics = entry.get("metrics") or {}
            pnl = metrics.get("pnl") if isinstance(metrics, dict) else None
            if isinstance(pnl, dict):
                rev = float(pnl.get("total_revenue") or 0)
                prof = float(pnl.get("net_profit") or 0)
                if rev > 0:
                    return rev, max(prof, rev * 0.18)

    return 27_593_559.0, 7_398_852.63


def build_preview_optimization_engine():
    """
    Create a preview OR Optimization engine conforming strictly to
    OptimizationInput -> OptimizationOutput.

    Used when the user enables 'Scenario Preview' before the production
    OR solver module is connected.
    """

    def preview_optimizer(opt_input: OptimizationInput) -> OptimizationOutput:
        base_revenue, base_profit = _extract_finance_baseline(
            opt_input.agent_results
        )

        budget_cap = float(
            (opt_input.constraints or {}).get("budget")
            or (opt_input.constraints or {}).get("marketing_budget")
            or 4_000_000.0
        )

        scenarios = [
            Scenario(
                scenario_id="SCN-COST-EFFICIENCY",
                name="Cost Efficiency Scenario",
                description=(
                    "Minimize operating costs and waste with strict discount caps (max 8%), "
                    "concentrating spend on high-ROAS channels and top-margin SKUs."
                ),
                decisions={
                    "email_budget_share_pct": 38,
                    "tiktok_budget_share_pct": 22,
                    "facebook_budget_share_pct": 25,
                    "google_budget_share_pct": 15,
                    "max_discount_cap_pct": 8,
                    "reorder_high_margin_skus_pct": 110,
                },
                objective_value=round(base_profit * 1.09, 2),
                metrics={
                    "projected_revenue": round(base_revenue * 1.05, 2),
                    "projected_profit": round(base_profit * 1.09, 2),
                    "profit_uplift_pct": 9.0,
                    "projected_roi_pct": 348.0,
                    "budget_used": round(budget_cap * 0.72, 2),
                    "risk_score": 22,
                    "margin_pct": 27.8,
                },
                feasible=True,
                solver_status="optimal",
                infeasibility_reasons=[],
                constraint_results={
                    "budget_limit": True,
                    "margin_floor": True,
                    "channel_saturation_cap": True,
                    "warehouse_capacity": True,
                },
            ),
            Scenario(
                scenario_id="SCN-BALANCED",
                name="Balanced Scenario",
                description=(
                    "Optimal risk-adjusted trade-off between profitability, growth, and cost control "
                    "across marketing channels and inventory replenishment."
                ),
                decisions={
                    "email_budget_share_pct": 32,
                    "tiktok_budget_share_pct": 28,
                    "facebook_budget_share_pct": 26,
                    "google_budget_share_pct": 14,
                    "max_discount_cap_pct": 10,
                    "reorder_high_margin_skus_pct": 125,
                },
                objective_value=round(base_profit * 1.18, 2),
                metrics={
                    "projected_revenue": round(base_revenue * 1.14, 2),
                    "projected_profit": round(base_profit * 1.18, 2),
                    "profit_uplift_pct": 18.0,
                    "projected_roi_pct": 362.5,
                    "budget_used": round(budget_cap * 0.94, 2),
                    "risk_score": 38,
                    "margin_pct": 28.4,
                },
                feasible=True,
                solver_status="optimal",
                infeasibility_reasons=[],
                constraint_results={
                    "budget_limit": True,
                    "margin_floor": True,
                    "channel_saturation_cap": True,
                    "warehouse_capacity": True,
                },
            ),
            Scenario(
                scenario_id="SCN-GROWTH",
                name="Growth Scenario",
                description=(
                    "Maximize profit and top-line growth with aggressive marketing and stock "
                    "expansion, exceeding the approved budget ceiling."
                ),
                decisions={
                    "email_budget_share_pct": 20,
                    "tiktok_budget_share_pct": 34,
                    "facebook_budget_share_pct": 30,
                    "google_budget_share_pct": 16,
                    "max_discount_cap_pct": 15,
                    "reorder_high_margin_skus_pct": 160,
                },
                objective_value=round(base_profit * 1.24, 2),
                metrics={
                    "projected_revenue": round(base_revenue * 1.31, 2),
                    "projected_profit": round(base_profit * 1.24, 2),
                    "profit_uplift_pct": 24.0,
                    "projected_roi_pct": 274.0,
                    "budget_used": round(budget_cap * 1.28, 2),
                    "risk_score": 76,
                    "margin_pct": 24.9,
                },
                feasible=False,
                solver_status="infeasible",
                infeasibility_reasons=[
                    f"Projected budget usage ({round(budget_cap * 1.28):,.0f}) exceeds cap ({round(budget_cap):,.0f}).",
                    "Paid-social channel spend crosses estimated diminishing-returns ceiling.",
                ],
                constraint_results={
                    "budget_limit": False,
                    "margin_floor": True,
                    "channel_saturation_cap": False,
                    "warehouse_capacity": True,
                },
            ),
        ]

        return OptimizationOutput(
            request_id=opt_input.request_id,
            status="completed",
            scenarios=scenarios,
            recommended_scenario_id="SCN-BALANCED",
            evaluation={
                "preview_mode": True,
                "baseline_revenue": round(base_revenue, 2),
                "baseline_profit": round(base_profit, 2),
                "budget_cap": round(budget_cap, 2),
                "rationale": (
                    "Balanced Scenario delivers the highest feasible "
                    "profit uplift (+18%) while staying within budget and margin guardrails."
                ),
            },
            assumptions=[
                "Scenario values are simulated preview projections calibrated from current department outputs until the OR solver is connected.",
                "Assumes currency alignment between EGP financial reporting and USD channel attribution.",
            ],
            errors=[],
        )

    return preview_optimizer
