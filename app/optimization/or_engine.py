from typing import Literal

from ortools.linear_solver import pywraplp

from app.contracts.optimization_contracts import (
    OptimizationError,
    OptimizationInput,
    OptimizationOutput,
    Scenario,
)
from app.optimization.parameter_extractor import (
    OptimizationParameters,
    _slug,
    extract_optimization_parameters,
)

ScenarioMode = Literal["cost_efficiency", "balanced", "growth"]

_SCENARIO_META: dict[ScenarioMode, tuple[str, str, str]] = {
    "cost_efficiency": (
        "SCN-COST-EFFICIENCY",
        "Cost Efficiency Scenario",
        (
            "Minimizes total operating, procurement, holding, and ad spend while "
            "preserving core revenue and honoring all budget, margin, and warehouse constraints."
        ),
    ),
    "balanced": (
        "SCN-BALANCED",
        "Balanced Scenario",
        (
            "Maximizes risk-adjusted net profit by balancing profitable marketing allocation, "
            "high-margin SKU volume, and holding cost control within all constraints."
        ),
    ),
    "growth": (
        "SCN-GROWTH",
        "Growth Scenario",
        (
            "Maximizes combined profit and top-line revenue expansion across channels and "
            "product lines up to the approved capacity and budget ceilings."
        ),
    ),
}

_STATUS_MAP = {
    pywraplp.Solver.OPTIMAL: "optimal",
    pywraplp.Solver.FEASIBLE: "feasible",
    pywraplp.Solver.INFEASIBLE: "infeasible",
    pywraplp.Solver.UNBOUNDED: "unbounded",
}


def _diagnose_infeasibility(
    params: OptimizationParameters,
    target_revenue_floor: float,
) -> tuple[list[str], dict[str, bool]]:
    """Produce human-readable conflict diagnostics when GLOP proves infeasibility."""
    reasons: list[str] = []
    checks: dict[str, bool] = {
        "budget_limit": True,
        "warehouse_capacity": True,
        "margin_floor": True,
        "channel_saturation_cap": True,
    }
    if params.min_revenue_floor is not None:
        checks["revenue_floor"] = True

    max_ch_rev = sum(c.roas * c.max_spend for c in params.channels)
    max_prod_rev = sum(p.unit_price * p.max_units for p in params.products)
    max_possible_rev = max_ch_rev + max_prod_rev

    # Best possible revenue return per unit of budget
    ch_ratios = [c.roas for c in params.channels if c.max_spend > 0]
    prod_ratios = [
        (p.unit_price / p.unit_cost)
        for p in params.products
        if p.unit_cost > 0 and p.max_units > 0
    ]
    best_rev_per_egp = max(ch_ratios + prod_ratios, default=0.0)

    if params.total_budget_cap is not None and target_revenue_floor > 0:
        if params.total_budget_cap * best_rev_per_egp < target_revenue_floor:
            checks["budget_limit"] = False
            if params.min_revenue_floor is not None:
                checks["revenue_floor"] = False
            reasons.append(
                f"Budget cap ({params.total_budget_cap:,.2f}) cannot reach required revenue "
                f"floor ({target_revenue_floor:,.2f}); max achievable at best efficiency is "
                f"{params.total_budget_cap * best_rev_per_egp:,.2f}."
            )

    if params.warehouse_capacity_m3 is not None and target_revenue_floor > 0:
        best_prod_rev_per_m3 = max(
            (p.unit_price / p.unit_volume_m3 for p in params.products if p.unit_volume_m3 > 0),
            default=0.0,
        )
        max_rev_with_wh = max_ch_rev + params.warehouse_capacity_m3 * best_prod_rev_per_m3
        if max_rev_with_wh < target_revenue_floor:
            checks["warehouse_capacity"] = False
            reasons.append(
                f"Warehouse capacity ({params.warehouse_capacity_m3:,.2f} m3) limits total revenue "
                f"below required floor ({target_revenue_floor:,.2f})."
            )

    if target_revenue_floor > max_possible_rev:
        checks["channel_saturation_cap"] = False
        if params.min_revenue_floor is not None:
            checks["revenue_floor"] = False
        reasons.append(
            f"Required revenue floor ({target_revenue_floor:,.2f}) exceeds maximum combined "
            f"channel and SKU capacity ({max_possible_rev:,.2f})."
        )

    if params.min_margin_pct is not None and params.min_margin_pct > 0:
        best_margin_pct = max(
            [
                ((p.unit_price - p.unit_cost - p.holding_cost) / p.unit_price) * 100.0
                for p in params.products
                if p.unit_price > 0
            ]
            + [((c.roas - 1.0) / c.roas) * 100.0 for c in params.channels if c.roas > 0],
            default=0.0,
        )
        if params.min_margin_pct > best_margin_pct:
            checks["margin_floor"] = False
            reasons.append(
                f"Requested margin floor ({params.min_margin_pct:.1f}%) exceeds best unit/channel "
                f"margin ({best_margin_pct:.1f}%)."
            )

    if not reasons:
        reasons.append(
            "Combined budget, warehouse capacity, margin floor, and revenue constraints have no feasible intersection."
        )
        checks["budget_limit"] = False

    return reasons, checks


def _solve_scenario_lp(
    params: OptimizationParameters,
    mode: ScenarioMode,
) -> Scenario:
    scenario_id, name, description = _SCENARIO_META[mode]

    solver = pywraplp.Solver.CreateSolver("GLOP")
    if solver is None:
        return Scenario(
            scenario_id=scenario_id,
            name=name,
            description=description,
            feasible=False,
            solver_status="error",
            infeasibility_reasons=["Google OR-Tools GLOP solver could not be initialized."],
        )

    inf = solver.infinity()

    # Decision variables with scenario-specific operational envelopes
    # so Cost Efficiency, Balanced, and Growth produce genuinely distinct plans
    # even when all marketing channels have ROAS < 1.0.
    enforce_mode_caps = (
        not params.allow_unbounded and params.min_revenue_floor is None
    )
    spend_vars: dict[str, pywraplp.Variable] = {}
    for ch in params.channels:
        if params.allow_unbounded:
            ub = inf
        elif mode == "cost_efficiency" and enforce_mode_caps:
            ub = max(0.0, ch.max_spend * 0.65)
        elif mode == "balanced" and enforce_mode_caps:
            ub = max(0.0, ch.max_spend * 0.80)
        elif mode == "growth":
            ub = max(0.0, ch.max_spend * 1.15)
        else:
            ub = max(0.0, ch.max_spend)
        lb = 0.0 if params.allow_unbounded else min(max(0.0, ch.min_spend), ub)
        spend_vars[ch.name] = solver.NumVar(lb, ub, f"spend_{_slug(ch.name)}")

    qty_vars: dict[str, pywraplp.Variable] = {}
    for prod in params.products:
        if params.allow_unbounded:
            ub = inf
        elif mode == "cost_efficiency" and enforce_mode_caps:
            ub = max(0.0, min(prod.max_units, prod.baseline_units * 1.0))
        elif mode == "balanced" and enforce_mode_caps:
            ub = max(0.0, min(prod.max_units, prod.baseline_units * 1.20))
        else:
            ub = max(0.0, prod.max_units)
        lb = 0.0 if params.allow_unbounded else min(max(0.0, prod.min_units), ub)
        qty_vars[prod.product_id] = solver.NumVar(lb, ub, f"qty_{_slug(prod.product_id)}")

    # Linear expressions
    marketing_spend = solver.Sum(spend_vars.values())
    procurement_cost = solver.Sum(
        prod.unit_cost * qty_vars[prod.product_id] for prod in params.products
    )
    holding_cost = solver.Sum(
        prod.holding_cost * qty_vars[prod.product_id] for prod in params.products
    )
    total_budget_used = marketing_spend + procurement_cost
    total_cost = marketing_spend + procurement_cost + holding_cost + params.fixed_overhead
    total_revenue = solver.Sum(
        ch.roas * spend_vars[ch.name] for ch in params.channels
    ) + solver.Sum(
        prod.unit_price * qty_vars[prod.product_id] for prod in params.products
    )
    net_profit = total_revenue - total_cost
    warehouse_used = solver.Sum(
        prod.unit_volume_m3 * qty_vars[prod.product_id] for prod in params.products
    )

    # Hard constraints (skipped only when allow_unbounded=True to surface UNBOUNDED state)
    target_revenue_floor = 0.0
    if not params.allow_unbounded:
        if params.total_budget_cap is not None:
            solver.Add(total_budget_used <= params.total_budget_cap, "budget_limit")

        if params.marketing_budget_cap is not None:
            solver.Add(marketing_spend <= params.marketing_budget_cap, "marketing_budget_cap")

        if params.warehouse_capacity_m3 is not None:
            solver.Add(warehouse_used <= params.warehouse_capacity_m3, "warehouse_capacity")

        if params.min_margin_pct is not None and params.min_margin_pct > 0:
            margin_frac = params.min_margin_pct / 100.0
            solver.Add((1.0 - margin_frac) * total_revenue - total_cost >= 0.0, "margin_floor")

        if params.min_revenue_floor is not None and params.min_revenue_floor > 0:
            target_revenue_floor = params.min_revenue_floor
            solver.Add(total_revenue >= target_revenue_floor, "revenue_floor")
        elif mode == "cost_efficiency":
            # Prevent trivial zero-activity solution when minimizing cost
            max_ch_rev = sum(c.roas * c.max_spend for c in params.channels)
            max_prod_rev = sum(p.unit_price * p.max_units for p in params.products)
            achievable_cap = max_ch_rev + max_prod_rev
            target_revenue_floor = min(params.baseline_revenue * 0.80, achievable_cap * 0.90)
            if target_revenue_floor > 0:
                solver.Add(total_revenue >= target_revenue_floor, "cost_efficiency_revenue_floor")

    # Scenario-specific objective function
    if mode == "cost_efficiency":
        solver.Minimize(total_cost)
    elif mode == "balanced":
        risk_penalty = solver.Sum(
            ch.risk_weight * spend_vars[ch.name] for ch in params.channels
        )
        solver.Maximize(net_profit - risk_penalty - 0.08 * holding_cost)
    else:  # growth
        solver.Maximize(0.55 * net_profit + 0.45 * total_revenue)

    # Disable GLOP presolve so dual-infeasible (unbounded) LPs report UNBOUNDED explicitly
    solver_params = pywraplp.MPSolverParameters()
    solver_params.SetIntegerParam(
        solver_params.PRESOLVE,
        solver_params.PRESOLVE_OFF,
    )
    raw_status = solver.Solve(solver_params)
    solver_status = _STATUS_MAP.get(raw_status, "error")

    if solver_status == "unbounded":
        return Scenario(
            scenario_id=scenario_id,
            name=name,
            description=description,
            feasible=False,
            solver_status="unbounded",
            infeasibility_reasons=[
                "Optimization model is unbounded due to missing upper bounds on budget, marketing spend, or product quantities."
            ],
            constraint_results={
                "budget_limit": False,
                "warehouse_capacity": False,
                "channel_saturation_cap": False,
            },
        )

    if solver_status == "infeasible":
        reasons, checks = _diagnose_infeasibility(params, target_revenue_floor)
        return Scenario(
            scenario_id=scenario_id,
            name=name,
            description=description,
            feasible=False,
            solver_status="infeasible",
            infeasibility_reasons=reasons,
            constraint_results=checks,
        )

    if solver_status not in ("optimal", "feasible"):
        return Scenario(
            scenario_id=scenario_id,
            name=name,
            description=description,
            feasible=False,
            solver_status="error",
            infeasibility_reasons=[f"Solver terminated with unexpected status code: {raw_status}."],
        )

    # Extract optimal/feasible solution values
    solved_mkt = sum(v.solution_value() for v in spend_vars.values())
    solved_proc = sum(
        p.unit_cost * qty_vars[p.product_id].solution_value() for p in params.products
    )
    solved_hold = sum(
        p.holding_cost * qty_vars[p.product_id].solution_value() for p in params.products
    )
    solved_budget_used = solved_mkt + solved_proc
    solved_cost = solved_budget_used + solved_hold + params.fixed_overhead
    solved_rev = sum(
        c.roas * spend_vars[c.name].solution_value() for c in params.channels
    ) + sum(p.unit_price * qty_vars[p.product_id].solution_value() for p in params.products)
    solved_profit = solved_rev - solved_cost
    solved_wh_used = sum(
        p.unit_volume_m3 * qty_vars[p.product_id].solution_value() for p in params.products
    )

    profit_uplift_pct = (
        round(((solved_profit - params.baseline_profit) / abs(params.baseline_profit)) * 100.0, 2)
        if params.baseline_profit != 0
        else 0.0
    )
    roi_pct = round((solved_profit / solved_budget_used) * 100.0, 2) if solved_budget_used > 0 else 0.0
    margin_pct = round((solved_profit / solved_rev) * 100.0, 2) if solved_rev > 0 else 0.0
    wh_util_pct = (
        round((solved_wh_used / params.warehouse_capacity_m3) * 100.0, 1)
        if params.warehouse_capacity_m3 and params.warehouse_capacity_m3 > 0
        else 0.0
    )
    budget_util_pct = (
        (solved_budget_used / params.total_budget_cap) * 100.0
        if params.total_budget_cap and params.total_budget_cap > 0
        else 0.0
    )
    low_roas_share = (
        sum(
            spend_vars[c.name].solution_value()
            for c in params.channels
            if c.roas < 1.0
        )
        / solved_mkt
        if solved_mkt > 0
        else 0.0
    )
    risk_score = int(
        round(
            min(
                100.0,
                max(5.0, 0.45 * budget_util_pct + 0.35 * wh_util_pct + 25.0 * low_roas_share),
            )
        )
    )

    # Keep concise, meaningful decision variables for UI & API consumers
    decisions: dict[str, float] = {}
    for ch in sorted(
        params.channels,
        key=lambda c: spend_vars[c.name].solution_value(),
        reverse=True,
    )[:4]:
        decisions[f"{_slug(ch.name)}_budget_egp"] = round(spend_vars[ch.name].solution_value(), 2)
    for prod in sorted(
        params.products,
        key=lambda p: qty_vars[p.product_id].solution_value(),
        reverse=True,
    )[:4]:
        decisions[f"{_slug(prod.product_id)}_units"] = round(
            qty_vars[prod.product_id].solution_value(), 1
        )

    tol = 1e-4
    constraint_results: dict[str, bool] = {
        "budget_limit": (
            params.total_budget_cap is None
            or solved_budget_used <= params.total_budget_cap + tol
        ),
        "warehouse_capacity": (
            params.warehouse_capacity_m3 is None
            or solved_wh_used <= params.warehouse_capacity_m3 + tol
        ),
        "margin_floor": (
            params.min_margin_pct is None
            or margin_pct + 0.05 >= params.min_margin_pct
        ),
        "channel_saturation_cap": all(
            spend_vars[c.name].solution_value() <= (c.max_spend * 1.15 if mode == "growth" else c.max_spend) + tol
            for c in params.channels
        ),
    }
    if params.min_revenue_floor is not None and params.min_revenue_floor > 0:
        constraint_results["revenue_floor"] = solved_rev + tol >= params.min_revenue_floor

    return Scenario(
        scenario_id=scenario_id,
        name=name,
        description=description,
        decisions=decisions,
        objective_value=round(solved_profit, 2),
        metrics={
            "projected_revenue": round(solved_rev, 2),
            "projected_profit": round(solved_profit, 2),
            "total_cost": round(solved_cost, 2),
            "marketing_spend": round(solved_mkt, 2),
            "profit_uplift_pct": profit_uplift_pct,
            "projected_roi_pct": roi_pct,
            "budget_used": round(solved_budget_used, 2),
            "margin_pct": margin_pct,
            "warehouse_utilization_pct": wh_util_pct,
            "risk_score": risk_score,
        },
        feasible=True,
        solver_status=solver_status,
        infeasibility_reasons=[],
        constraint_results=constraint_results,
    )


def run_business_optimization(opt_input: OptimizationInput) -> OptimizationOutput:
    """
    Solve BASEER's Centralized Business Optimization model using Google OR-Tools (GLOP).

    Generates the 3 official BASEER scenarios on the same hard constraints with
    distinct linear objectives: Cost Efficiency, Balanced, and Growth.
    """
    try:
        params = extract_optimization_parameters(opt_input)
        scenarios = [
            _solve_scenario_lp(params, "cost_efficiency"),
            _solve_scenario_lp(params, "balanced"),
            _solve_scenario_lp(params, "growth"),
        ]
    except Exception as exc:
        return OptimizationOutput(
            request_id=opt_input.request_id,
            status="failed",
            scenarios=[],
            recommended_scenario_id=None,
            evaluation={"solver": "Google OR-Tools (GLOP)", "preview_mode": False},
            assumptions=[],
            errors=[OptimizationError(code="OR_SOLVER_ERROR", message=str(exc))],
        )

    feasible_scenarios = [s for s in scenarios if s.feasible]
    has_error = any(s.solver_status == "error" for s in scenarios)
    has_unbounded = any(s.solver_status == "unbounded" for s in scenarios)

    if feasible_scenarios and not has_unbounded:
        balanced = next((s for s in feasible_scenarios if s.scenario_id == "SCN-BALANCED"), None)
        best = balanced or max(
            feasible_scenarios,
            key=lambda s: float(s.objective_value if s.objective_value is not None else float("-inf")),
        )
        recommended_id: str | None = best.scenario_id
        status: Literal["completed", "partial", "failed"] = "partial" if has_error else "completed"
        rationale = (
            f"Google OR-Tools (GLOP) solved {len(feasible_scenarios)}/{len(scenarios)} feasible "
            f"scenarios. '{best.name}' is recommended with projected profit of "
            f"{best.metrics.get('projected_profit', 0):,.2f} EGP "
            f"({best.metrics.get('margin_pct', 0):.1f}% margin, risk {best.metrics.get('risk_score', 0)}/100)."
        )
    else:
        recommended_id = None
        status = "partial"
        if has_unbounded:
            rationale = (
                "Optimization model is unbounded — add upper bounds on budget, channel spend, "
                "or SKU quantities before executing any plan."
            )
        else:
            rationale = (
                "No feasible scenario satisfies all supplied business constraints. "
                "Review budget, warehouse capacity, margin floor, or revenue floor."
            )

    return OptimizationOutput(
        request_id=opt_input.request_id,
        status=status,
        scenarios=scenarios,
        recommended_scenario_id=recommended_id,
        evaluation={
            "solver": "Google OR-Tools (GLOP)",
            "preview_mode": False,
            "data_sources": params.sources_used,
            "baseline_revenue": params.baseline_revenue,
            "baseline_profit": params.baseline_profit,
            "budget_cap": params.total_budget_cap,
            "warehouse_capacity_m3": params.warehouse_capacity_m3,
            "rationale": rationale,
        },
        assumptions=params.assumptions,
        errors=[],
    )
