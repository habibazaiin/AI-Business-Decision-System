import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when executed directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.agents.finance.agent import FinanceAgent
from app.contracts.agent_input import AgentInput

LOGS_DIR = ROOT_DIR / "logs"

SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "sc_01_ar_pnl",
        "task_type": "financial_analysis",
        "user_request": "احسب صافي الربح وهامش الربح والمصروفات للفترة من سبتمبر إلى نوفمبر 2017.",
        "objective": "Analyze P&L, revenue, costs, and net profit margin for Sep-Nov 2017.",
        "context": {"start_date": "2017-09-01", "end_date": "2017-11-21"},
        "expected_tools": ["get_pnl_and_trends"],
    },
    {
        "id": "sc_02_en_budget",
        "task_type": "budget_monitoring",
        "user_request": "Check which departments exceeded their allocated budgets between September and November 2017 and report available budget.",
        "objective": "Evaluate departmental budget variance, available_budget, and budget_period.",
        "context": {"start_date": "2017-09-01", "end_date": "2017-11-21"},
        "expected_tools": ["get_budget_variance"],
    },
    {
        "id": "sc_03_ar_products",
        "task_type": "product_profitability_analysis",
        "user_request": "ما هي أكثر 5 منتجات ربحية وأكثر المنتجات خسارة بين سبتمبر ونوفمبر 2017؟",
        "objective": "Rank top and bottom SKUs by net profit and net margin.",
        "context": {"start_date": "2017-09-01", "end_date": "2017-11-21"},
        "expected_tools": ["get_product_profitability"],
    },
    {
        "id": "sc_04_en_single_product",
        "task_type": "product_profitability",
        "user_request": "Evaluate the 2017 profitability and unit economics for product 4244733e06e7ecb4970a6e2683c13e61.",
        "objective": "Assess unit cost, unit shipping, revenue, and net margin for one specific product.",
        "context": {
            "start_date": "2017-01-01",
            "end_date": "2017-11-21",
            "product_id": "4244733e06e7ecb4970a6e2683c13e61",
        },
        "expected_tools": ["get_pnl_and_trends"],
    },
    {
        "id": "sc_05_en_period_compare",
        "task_type": "period_comparison",
        "user_request": "Compare financial performance (revenue, expenses, net profit, margin) between September 2017 and October 2017.",
        "objective": "Compare Period A (2017-09-01 to 2017-09-30) vs Period B (2017-10-01 to 2017-10-31).",
        "context": {"start_date": "2017-09-01", "end_date": "2017-10-31"},
        "expected_tools": ["compare_two_periods"],
    },
    {
        "id": "sc_06_en_what_if",
        "task_type": "financial_feasibility_assessment",
        "user_request": "Simulate increasing selling prices by 10% and cutting marketing spend by 15% for Sep-Nov 2017.",
        "objective": "Assess profitability and budget feasibility under a pricing and marketing scenario.",
        "context": {"start_date": "2017-09-01", "end_date": "2017-11-21"},
        "expected_tools": ["run_what_if_simulation"],
    },
    {
        "id": "sc_07_ar_inventory_po",
        "task_type": "inventory_financial_exposure",
        "user_request": "ما هي قيمة رأس المال المحتجز في المخزون وإجمالي أوامر الشراء من الموردين في الفترة من سبتمبر إلى نوفمبر 2017؟",
        "objective": "Evaluate tied-up inventory capital and purchase order commitments.",
        "context": {"start_date": "2017-09-01", "end_date": "2017-11-21"},
        "expected_tools": ["get_inventory_financial_exposure"],
    },
    {
        "id": "sc_08_ar_multi_tool",
        "task_type": "period_comparison_and_simulation",
        "user_request": "قارن بين سبتمبر 2017 وأكتوبر 2017، واحسب تأثير خصم 5% أقل على صافي الربح، مع مراجعة الميزانية.",
        "objective": "Execute period comparison, what-if discount simulation, and budget check together.",
        "context": {"start_date": "2017-09-01", "end_date": "2017-11-21"},
        "expected_tools": ["compare_two_periods", "run_what_if_simulation", "get_budget_variance"],
    },
]


def _check_or_fields(data: dict[str, Any]) -> dict[str, bool]:
    dept_budgets = data.get("department_budgets") or []
    prod_econ = data.get("product_unit_economics") or []
    cost_params = data.get("cost_parameters") or {}
    return {
        "available_budget": bool(dept_budgets and "available_budget" in dept_budgets[0]),
        "budget_period": bool(dept_budgets and "budget_period" in dept_budgets[0]),
        "unit_purchase_cost": bool(prod_econ and "unit_purchase_cost" in prod_econ[0]),
        "supplier_unit_purchase_costs": "supplier_unit_purchase_costs" in data,
        "unit_shipping_cost": bool(prod_econ and "unit_shipping_cost" in prod_econ[0]),
        "fixed_operational_costs": "fixed_operational_costs" in cost_params,
        "variable_operational_costs": "variable_operational_costs" in cost_params,
        "product_profit_margin": bool(prod_econ and "product_profit_margin" in prod_econ[0]),
        "minimum_cash_reserve": "minimum_cash_reserve" in cost_params,
        "budget_allocation_limits": "budget_allocation_limits" in cost_params,
    }


def run_evaluation(use_llm: bool = True) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = LOGS_DIR / f"finance_eval_{ts}.json"
    log_path = LOGS_DIR / f"finance_eval_{ts}.log"

    agent = FinanceAgent(use_llm=use_llm)
    results: list[dict[str, Any]] = []
    log_lines: list[str] = [
        f"=== Finance Agent Full Evaluation ({ts}) | use_llm={use_llm} ===",
        "",
    ]

    for sc in SCENARIOS:
        print(f"Running {sc['id']} ...")
        agent_input = AgentInput(
            request_id=f"eval_{sc['id']}",
            task_id=f"task_{sc['id']}",
            task_type=sc["task_type"],
            task_description=sc["objective"],
            user_request=sc["user_request"],
            objective=sc["objective"],
            context=sc["context"],
            data_references=[
                "sales.orders",
                "sales.order_items",
                "finance.product_cost_history",
                "finance.expense_transactions",
                "finance.budgets",
                "inventory.purchase_orders",
                "inventory.inventory_snapshots",
                "marketing.campaign_performance",
            ],
            constraints={},
            agent_name="FinanceAgent",
        )

        t0 = time.perf_counter()
        out = agent.run(agent_input)
        elapsed_s = round(time.perf_counter() - t0, 2)

        tool_summary = out.metrics.get("tool_execution_summary", {})
        tools_used = tool_summary.get("tools_used", [])
        counts = Counter(tools_used)
        repeated_tools = {k: v for k, v in counts.items() if v > 1}
        error_codes = [e.code for e in out.errors]
        loop_detected = bool(
            "MAX_TOOL_ROUNDS_EXCEEDED" in error_codes
            or any(v >= 3 for v in counts.values())
        )

        expected = set(sc["expected_tools"])
        missing_expected = sorted(expected - set(tools_used)) if use_llm else []
        or_fields = _check_or_fields(out.data or {})

        record = {
            "scenario_id": sc["id"],
            "task_type": sc["task_type"],
            "status": out.status,
            "latency_sec": elapsed_s,
            "execution_mode": out.metrics.get("execution_mode"),
            "total_tool_calls": tool_summary.get("total_calls", 0),
            "tools_used": tools_used,
            "repeated_tools": repeated_tools,
            "expected_tools": sorted(expected),
            "missing_expected_tools": missing_expected,
            "loop_detected": loop_detected,
            "findings_count": len(out.findings),
            "recommendations_count": len(out.recommendations),
            "risks_count": len(out.risks),
            "errors": [{"code": e.code, "message": e.message} for e in out.errors],
            "or_fields_present": or_fields,
            "summary": out.summary,
        }
        results.append(record)

        log_lines.extend(
            [
                f"[{sc['id']}] status={out.status} | time={elapsed_s}s | mode={record['execution_mode']}",
                f"  Prompt   : {sc['user_request']}",
                f"  Tools    : {tools_used} (total={record['total_tool_calls']})",
                f"  Expected : {record['expected_tools']} | Missing: {missing_expected}",
                f"  Repeats  : {repeated_tools or 'None'} | Loop? {loop_detected}",
                f"  OR Fields: { {k: v for k, v in or_fields.items() if not v} or 'ALL PRESENT' }",
                f"  Errors   : {error_codes or 'None'}",
                f"  Summary  : {out.summary}",
                "",
            ]
        )

    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log_path.write_text("\n".join(log_lines), encoding="utf-8")

    print("\n=== SUMMARY ===")
    for r in results:
        print(
            f"{r['scenario_id']:26s} | status={r['status']:9s} | "
            f"tools={len(r['tools_used'])} | loop={str(r['loop_detected']):5s} | "
            f"time={r['latency_sec']:5.2f}s"
        )
    print(f"\nSaved JSON report: {json_path}")
    print(f"Saved readable log: {log_path}")


if __name__ == "__main__":
    use_llm_flag = "--no-llm" not in sys.argv
    run_evaluation(use_llm=use_llm_flag)
