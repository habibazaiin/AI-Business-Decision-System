"""
BASEER (بصير) — OR Optimization Layer Evaluation Harness

Evaluates Google OR-Tools (GLOP) engine across 5 deterministic suites:
  Suite 1: Solver Status Detection (Optimal / Feasible / Infeasible / Unbounded)
  Suite 2: Hard Constraint Satisfaction Rate (budget, mkt cap, warehouse, margin, revenue, saturation)
  Suite 3: 3-Scenario Differentiation & Economic Ordering (incl. sub-1 ROAS Q3 2017 data)
  Suite 4: Multi-Agent Parameter Extraction & Graceful Fallback
  Suite 5: Escalation Alignment (all-infeasible & unbounded -> required escalation)

Usage:
  .\\.venv\\Scripts\\python.exe tests/optimization/eval_optimization.py --save-report
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.contracts.optimization_contracts import OptimizationInput
from app.optimization import run_business_optimization
from app.orchestration.response_aggregator import aggregate_final_response


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _full_agent_results() -> dict[str, Any]:
    return {
        "FinanceAgent": [
            {
                "task_id": "F1",
                "status": "completed",
                "metrics": {
                    "pnl": {
                        "total_revenue": 1_200_000.0,
                        "net_profit": 310_000.0,
                        "total_expenses": 890_000.0,
                        "total_operational_cost": 120_000.0,
                        "total_shipping_cost": 45_000.0,
                        "total_marketing_cost": 180_000.0,
                        "net_margin_pct": 25.83,
                    }
                },
                "data": {
                    "product_unit_economics": [
                        {
                            "product_id": "PROD_001",
                            "product_name": "Alpha Widget",
                            "units_sold": 1200,
                            "revenue": 480_000.0,
                            "product_cost": 216_000.0,
                        },
                        {
                            "product_id": "PROD_002",
                            "product_name": "Beta Gadget",
                            "units_sold": 800,
                            "revenue": 320_000.0,
                            "product_cost": 192_000.0,
                        },
                    ]
                },
            }
        ],
        "MarketingAgent": [
            {
                "task_id": "M1",
                "status": "completed",
                "data": {
                    "tool_calls": [
                        {
                            "tool_name": "compare_marketing_channels",
                            "result": json.dumps(
                                {
                                    "data": {
                                        "channels": [
                                            {"channel": "email", "ad_spend": 40_000, "roas": 3.8},
                                            {"channel": "paid_search", "ad_spend": 60_000, "roas": 2.4},
                                            {"channel": "social", "ad_spend": 50_000, "roas": 1.6},
                                            {"channel": "display", "ad_spend": 30_000, "roas": 0.4},
                                        ]
                                    }
                                }
                            ),
                        }
                    ]
                },
            }
        ],
        "InventoryAgent": [
            {
                "task_id": "I1",
                "status": "completed",
                "data": {
                    "warehouse_results": [
                        {"warehouse_id": "WH-1", "available_capacity": 180.0},
                        {"warehouse_id": "WH-2", "available_capacity": 120.0},
                    ],
                    "results": [{"product_id": "PROD_001", "status": "stockout_risk"}],
                },
            }
        ],
        "SalesAgent": [
            {
                "task_id": "S1",
                "status": "completed",
                "data": {
                    "result": {
                        "net_revenue": 1_200_000.0,
                        "highest_revenue": [
                            {
                                "product_id": "PROD_003",
                                "product_name": "Gamma Pro",
                                "total_quantity": 500,
                                "net_revenue": 250_000.0,
                            }
                        ],
                    }
                },
            }
        ],
    }


def _sub1_roas_results() -> dict[str, Any]:
    res = _full_agent_results()
    res["MarketingAgent"][0]["data"]["tool_calls"][0]["result"] = json.dumps(
        {
            "data": {
                "channels": [
                    {"channel": "organic", "ad_spend": 5_319.52, "roas": 0.18},
                    {"channel": "paid_search", "ad_spend": 433.04, "roas": 0.18},
                    {"channel": "display", "ad_spend": 3_483.24, "roas": 0.16},
                    {"channel": "social", "ad_spend": 4_000.0, "roas": 0.16},
                    {"channel": "affiliate", "ad_spend": 5_136.12, "roas": 0.15},
                ]
            }
        }
    )
    return res


def _timed_solve(opt_input: OptimizationInput, latencies_ms: list[float]):
    t0 = time.perf_counter()
    out = run_business_optimization(opt_input)
    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return out


def run_optimization_eval() -> dict[str, Any]:
    latencies_ms: list[float] = []
    failures: list[dict[str, Any]] = []

    # ----------------------------------
    # Suite 1: Solver Status Detection (8 cases)
    # ----------------------------------
    status_cases: list[tuple[str, OptimizationInput, str]] = [
        (
            "optimal_full",
            OptimizationInput(
                request_id="s1-opt",
                objective="Maximize profit",
                constraints={"budget": 800_000, "warehouse_capacity": 250},
                agent_results=_full_agent_results(),
            ),
            "optimal",
        ),
        (
            "tight_feasible",
            OptimizationInput(
                request_id="s1-tight",
                objective="Tight budget",
                constraints={"budget": 200_000, "min_revenue": 400_000},
                agent_results=_full_agent_results(),
            ),
            "optimal",
        ),
        (
            "infeasible_budget_vs_rev",
            OptimizationInput(
                request_id="s1-inf-b",
                objective="Impossible revenue",
                constraints={"budget": 500, "min_revenue": 10_000_000},
                agent_results=_full_agent_results(),
            ),
            "infeasible",
        ),
        (
            "infeasible_warehouse_vs_rev",
            OptimizationInput(
                request_id="s1-inf-w",
                objective="Tiny warehouse",
                constraints={"warehouse_capacity": 0.1, "marketing_budget": 10, "min_revenue": 1_000_000},
                agent_results=_full_agent_results(),
            ),
            "infeasible",
        ),
        (
            "infeasible_margin_floor",
            OptimizationInput(
                request_id="s1-inf-m",
                objective="Impossible margin",
                constraints={"min_margin_pct": 99.0, "min_revenue": 200_000},
                agent_results=_full_agent_results(),
            ),
            "infeasible",
        ),
        (
            "unbounded_no_caps",
            OptimizationInput(
                request_id="s1-unb",
                objective="No upper bounds",
                constraints={"allow_unbounded": True},
                agent_results=_full_agent_results(),
            ),
            "unbounded",
        ),
        (
            "formatted_string_constraints",
            OptimizationInput(
                request_id="s1-str",
                objective="String formatted caps",
                constraints={"budget": "500,000 EGP", "min_margin_pct": "20%"},
                agent_results=_full_agent_results(),
            ),
            "optimal",
        ),
        (
            "sub1_roas_optimal",
            OptimizationInput(
                request_id="s1-sub1",
                objective="Q3 2017 sub-1 ROAS channels",
                constraints={},
                agent_results=_sub1_roas_results(),
            ),
            "optimal",
        ),
    ]

    s1_ok = 0
    for name, opt_in, expected in status_cases:
        out = _timed_solve(opt_in, latencies_ms)
        if expected == "unbounded":
            ok = any(s.solver_status == "unbounded" for s in out.scenarios) and out.recommended_scenario_id is None
        elif expected == "infeasible":
            ok = all(s.solver_status == "infeasible" for s in out.scenarios) and out.recommended_scenario_id is None
        else:
            ok = out.status == "completed" and all(s.solver_status == "optimal" for s in out.scenarios)
        if ok:
            s1_ok += 1
        else:
            failures.append({
                "suite": "status_detection",
                "case": name,
                "expected": expected,
                "got": [s.solver_status for s in out.scenarios],
            })

    # ----------------------------------
    # Suite 2: Hard Constraint Satisfaction (6 cases)
    # ----------------------------------
    constraint_checks = [
        ("budget_limit", {"budget": 400_000}, lambda s: s.metrics["budget_used"] <= 400_000 + 1e-2),
        ("marketing_budget_cap", {"budget": 800_000, "marketing_budget": 100_000}, lambda s: s.metrics["marketing_spend"] <= 100_000 + 1e-2),
        ("warehouse_capacity", {"budget": 800_000, "warehouse_capacity": 120}, lambda s: s.constraint_results.get("warehouse_capacity") is True),
        ("margin_floor", {"budget": 800_000, "min_margin_pct": 20}, lambda s: s.metrics["margin_pct"] + 0.05 >= 20.0),
        ("revenue_floor", {"budget": 800_000, "min_revenue": 700_000}, lambda s: s.metrics["projected_revenue"] + 1e-2 >= 700_000),
        ("channel_saturation_cap", {"budget": 1_500_000}, lambda s: s.constraint_results.get("channel_saturation_cap") is True),
    ]
    s2_ok = 0
    for name, c, fn in constraint_checks:
        out = _timed_solve(
            OptimizationInput(
                request_id=f"s2-{name}",
                objective=f"Check {name}",
                constraints=c,
                agent_results=_full_agent_results(),
            ),
            latencies_ms,
        )
        ok = all(s.feasible and fn(s) for s in out.scenarios)
        if ok:
            s2_ok += 1
        else:
            failures.append({"suite": "constraint_satisfaction", "case": name, "got": [s.metrics for s in out.scenarios]})

    # ----------------------------------
    # Suite 3: Scenario Differentiation & Ordering (4 cases)
    # ----------------------------------
    out_std = _timed_solve(
        OptimizationInput(
            request_id="s3-std",
            objective="Standard differentiation",
            constraints={"budget": 800_000, "warehouse_capacity": 250},
            agent_results=_full_agent_results(),
        ),
        latencies_ms,
    )
    by_std = {s.scenario_id: s for s in out_std.scenarios}

    out_sub1 = _timed_solve(
        OptimizationInput(
            request_id="s3-sub1",
            objective="Sub-1 ROAS differentiation",
            constraints={},
            agent_results=_sub1_roas_results(),
        ),
        latencies_ms,
    )
    by_sub1 = {s.scenario_id: s for s in out_sub1.scenarios}

    diff_checks = [
        (
            "budget_ordering_std",
            by_std["SCN-COST-EFFICIENCY"].metrics["budget_used"]
            <= by_std["SCN-BALANCED"].metrics["budget_used"]
            <= by_std["SCN-GROWTH"].metrics["budget_used"]
            and by_std["SCN-COST-EFFICIENCY"].metrics["projected_revenue"]
            < by_std["SCN-BALANCED"].metrics["projected_revenue"]
            < by_std["SCN-GROWTH"].metrics["projected_revenue"],
        ),
        (
            "cost_efficiency_min_cost",
            by_std["SCN-COST-EFFICIENCY"].metrics["total_cost"]
            <= by_std["SCN-GROWTH"].metrics["total_cost"],
        ),
        (
            "balanced_vs_growth_sub1_roas",
            by_sub1["SCN-BALANCED"].metrics["budget_used"]
            < by_sub1["SCN-GROWTH"].metrics["budget_used"]
            and by_sub1["SCN-BALANCED"].decisions != by_sub1["SCN-GROWTH"].decisions,
        ),
        (
            "negative_roas_zeroed_in_balanced",
            by_std["SCN-BALANCED"].decisions.get("display_budget_egp", 0.0) == 0.0
            and all(
                by_sub1["SCN-BALANCED"].decisions.get(f"{ch}_budget_egp", 0.0) == 0.0
                for ch in ("organic", "paid_search", "display", "social", "affiliate")
            ),
        ),
    ]
    s3_ok = 0
    for name, passed in diff_checks:
        if passed:
            s3_ok += 1
        else:
            failures.append({"suite": "differentiation", "case": name})

    # ----------------------------------
    # Suite 4: Multi-Agent Extraction & Fallback (4 cases)
    # ----------------------------------
    full = _full_agent_results()
    extraction_cases = [
        ("all_4_agents", full, {"FinanceAgent", "MarketingAgent", "InventoryAgent", "SalesAgent"}, False),
        ("finance_marketing", {"FinanceAgent": full["FinanceAgent"], "MarketingAgent": full["MarketingAgent"]}, {"FinanceAgent", "MarketingAgent"}, False),
        ("sales_inventory", {"SalesAgent": full["SalesAgent"], "InventoryAgent": full["InventoryAgent"]}, {"SalesAgent", "InventoryAgent"}, True),
        ("empty_fallback", {}, set(), True),
    ]
    s4_ok = 0
    for name, res, expected_sources, expect_assumptions in extraction_cases:
        out = _timed_solve(
            OptimizationInput(
                request_id=f"s4-{name}",
                objective="Extraction check",
                constraints={},
                agent_results=res,
            ),
            latencies_ms,
        )
        ok = (
            out.status == "completed"
            and set(out.evaluation["data_sources"]) == expected_sources
            and (len(out.assumptions) >= 1 if expect_assumptions else True)
        )
        if ok:
            s4_ok += 1
        else:
            failures.append({"suite": "extraction", "case": name, "got_sources": out.evaluation.get("data_sources")})

    # ----------------------------------
    # Suite 5: Escalation Alignment (2 cases)
    # ----------------------------------
    s5_ok = 0
    for name, constraints in [
        ("infeasible_escalates", {"budget": 500, "min_revenue": 10_000_000}),
        ("unbounded_escalates", {"allow_unbounded": True}),
    ]:
        out = _timed_solve(
            OptimizationInput(
                request_id=f"s5-{name}",
                objective="Escalation check",
                constraints=constraints,
                agent_results=_full_agent_results(),
            ),
            latencies_ms,
        )
        resp = aggregate_final_response(
            {
                "request_id": f"s5-{name}",
                "agent_results": {"F1": {"agent_name": "FinanceAgent", "status": "completed", "summary": "ok"}},
                "optimization_results": out.model_dump(),
                "pending_components": [],
                "errors": [],
            }
        )
        if resp.escalation_required and resp.escalation_level == "required":
            s5_ok += 1
        else:
            failures.append({"suite": "escalation", "case": name, "got": resp.escalation_level})

    total = len(status_cases) + len(constraint_checks) + len(diff_checks) + len(extraction_cases) + 2
    passed = s1_ok + s2_ok + s3_ok + s4_ok + s5_ok
    avg_ms = round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "solver": "Google OR-Tools (GLOP)",
        "total_cases": total,
        "passed_cases": passed,
        "overall_accuracy": round(passed / total, 4),
        "avg_solve_latency_ms": avg_ms,
        "status_detection": {"passed": s1_ok, "total": len(status_cases), "accuracy": round(s1_ok / len(status_cases), 4)},
        "constraint_satisfaction": {"passed": s2_ok, "total": len(constraint_checks), "accuracy": round(s2_ok / len(constraint_checks), 4)},
        "scenario_differentiation": {"passed": s3_ok, "total": len(diff_checks), "accuracy": round(s3_ok / len(diff_checks), 4)},
        "agent_extraction": {"passed": s4_ok, "total": len(extraction_cases), "accuracy": round(s4_ok / len(extraction_cases), 4)},
        "escalation_alignment": {"passed": s5_ok, "total": 2, "accuracy": round(s5_ok / 2, 4)},
        "failures": failures,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# BASEER (بصير) — OR Optimization Evaluation Report",
        "",
        f"- **Generated At:** `{report['generated_at']}`",
        f"- **Solver:** `{report['solver']}`",
        f"- **Total Cases:** {report['total_cases']} ({report['passed_cases']} passed)",
        f"- **Overall Accuracy:** **{_pct(report['overall_accuracy'])}**",
        f"- **Avg Solve Latency (3 scenarios):** `{report['avg_solve_latency_ms']:.3f} ms`",
        "",
        "| Suite | Passed | Accuracy |",
        "|---|---|---|",
        f"| 1. Solver Status Detection | {report['status_detection']['passed']}/{report['status_detection']['total']} | **{_pct(report['status_detection']['accuracy'])}** |",
        f"| 2. Hard Constraint Satisfaction | {report['constraint_satisfaction']['passed']}/{report['constraint_satisfaction']['total']} | **{_pct(report['constraint_satisfaction']['accuracy'])}** |",
        f"| 3. 3-Scenario Differentiation & Ordering | {report['scenario_differentiation']['passed']}/{report['scenario_differentiation']['total']} | **{_pct(report['scenario_differentiation']['accuracy'])}** |",
        f"| 4. Multi-Agent Extraction & Fallback | {report['agent_extraction']['passed']}/{report['agent_extraction']['total']} | **{_pct(report['agent_extraction']['accuracy'])}** |",
        f"| 5. Escalation Alignment | {report['escalation_alignment']['passed']}/{report['escalation_alignment']['total']} | **{_pct(report['escalation_alignment']['accuracy'])}** |",
    ]
    if report["failures"]:
        lines.extend(["", "## Failures"])
        for f in report["failures"]:
            lines.append(f"- `{json.dumps(f, ensure_ascii=False)}`")
    return "\n".join(lines) + "\n"


def save_eval_report(report: dict[str, Any], output_dir: str | Path = "logs/eval") -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    jp = out / f"optimization_eval_{ts}.json"
    mp = out / f"optimization_eval_{ts}.md"
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    mp.write_text(format_markdown_report(report), encoding="utf-8")
    return jp, mp


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BASEER OR Optimization Engine.")
    parser.add_argument("--save-report", action="store_true", help="Save JSON and Markdown reports.")
    parser.add_argument("--output-dir", type=str, default="logs/eval")
    args = parser.parse_args()

    report = run_optimization_eval()
    print(format_markdown_report(report))
    if args.save_report:
        jp, mp = save_eval_report(report, output_dir=args.output_dir)
        print(f"Saved JSON report: {jp}")
        print(f"Saved Markdown report: {mp}")


if __name__ == "__main__":
    main()
