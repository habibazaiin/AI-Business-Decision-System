import os
import time
import pytest
from dotenv import load_dotenv

from app.agents.finance.agent import FinanceAgent
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentOutput, Finding

load_dotenv()

requires_db = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="DATABASE_URL is not configured in .env.",
)

requires_groq = pytest.mark.skipif(
    not os.getenv("GROQ_API_KEY"),
    reason="GROQ_API_KEY is not configured in .env.",
)

EVAL_BENCHMARK_CASES = [
    {
        "id": "eval_ar_pnl",
        "task_type": "profit_margin_calculation",
        "user_request": "احسب صافي الربح وهامش الربح في الربع الرابع 2026.",
        "objective": "Analyze Q4 2026 net profit and margins.",
        "expected_tools": {"get_pnl_and_trends"},
    },
    {
        "id": "eval_en_budget",
        "task_type": "budget_monitoring",
        "user_request": "Check if Marketing and Operations exceeded their budgets in November 2026.",
        "objective": "Evaluate departmental budget variance for November 2026.",
        "expected_tools": {"get_budget_variance"},
    },
    {
        "id": "eval_ar_products",
        "task_type": "product_profitability_analysis",
        "user_request": "ما هي أكثر المنتجات ربحية وأكثر المنتجات خسارة في 2026؟",
        "objective": "Identify top and loss-making products.",
        "expected_tools": {"get_product_profitability"},
    },
    {
        "id": "eval_en_what_if",
        "task_type": "financial_feasibility_assessment",
        "user_request": "Simulate increasing selling prices by 10% and cutting marketing spend by 15% in Q4 2026.",
        "objective": "Assess financial feasibility of price increase and ad cut.",
        "expected_tools": {"run_what_if_simulation"},
    },
]


def test_eval_upstream_pydantic_context_serialization(monkeypatch: pytest.MonkeyPatch):
    """Verify upstream AgentOutput objects in context are cleanly serialized for the LLM."""
    import pandas as pd

    sample_df = pd.DataFrame(
        [
            {
                "date": "2026-11-10",
                "product_id": "PROD_001",
                "product_name": "Alpha",
                "category": "Electronics",
                "order_count": 5,
                "units_sold": 10,
                "gross_revenue": 10000.0,
                "discounts": 500.0,
                "refunds": 0.0,
                "tax_amount": 0.0,
                "revenue": 9500.0,
                "product_cost": 4000.0,
                "missing_cost_units": 0,
                "has_missing_cost": False,
                "has_unknown_product": False,
                "shipping_cost": 300.0,
                "packaging_cost": 100.0,
                "operational_cost": 600.0,
                "other_operating_cost": 0.0,
                "unclassified_expense_cost": 0.0,
                "marketing_cost": 500.0,
            }
        ]
    )
    monkeypatch.setattr("app.agents.finance.agent.load_finance_dataframe", lambda **kwargs: sample_df)
    monkeypatch.setattr("app.agents.finance.agent.load_budgets_dataframe", lambda **kwargs: pd.DataFrame())
    monkeypatch.setattr("app.agents.finance.agent.fetch_purchase_orders_summary", lambda **kwargs: pd.DataFrame())
    monkeypatch.setattr("app.agents.finance.agent.fetch_table_date_coverage", lambda **kwargs: None)

    upstream_sales_output = AgentOutput(
        request_id="req_eval_ctx",
        task_id="task_sales_prev",
        agent_name="SalesAgent",
        status="completed",
        summary="PROD_001 drove 80% of November volume.",
        findings=[Finding(title="Top SKU", description="PROD_001 demand surged.", evidence=["Units: 10"])],
    )

    agent = FinanceAgent(use_llm=False)
    agent_input = AgentInput(
        request_id="req_eval_ctx",
        task_id="task_fin_next",
        task_type="profit_margin_calculation",
        task_description="Evaluate profitability considering upstream sales insights.",
        user_request="How profitable are our top-selling products?",
        objective="Calculate net profit margin.",
        context={"task_sales_prev": upstream_sales_output, "start_date": "2026-11-01", "end_date": "2026-11-30"},
        data_references=["sales.orders", "finance.product_cost_history"],
        constraints={},
        agent_name="FinanceAgent",
    )

    out = agent.run(agent_input)
    assert out.agent_name == "FinanceAgent"
    assert out.status == "completed"
    assert out.metrics["pnl"]["total_revenue"] == 9500.0


@requires_db
@requires_groq
@pytest.mark.parametrize("case", EVAL_BENCHMARK_CASES, ids=[c["id"] for c in EVAL_BENCHMARK_CASES])
def test_eval_bilingual_tool_selection_benchmark(case: dict):
    """Evaluate live Groq tool selection accuracy across Arabic & English business prompts."""
    time.sleep(2)
    agent = FinanceAgent(use_llm=True)
    agent_input = AgentInput(
        request_id=f"req_{case['id']}",
        task_id=f"task_{case['id']}",
        task_type=case["task_type"],
        task_description=case["objective"],
        user_request=case["user_request"],
        objective=case["objective"],
        context={"start_date": "2026-10-01", "end_date": "2026-12-13"},
        data_references=["sales.orders", "finance.expense_transactions", "finance.budgets"],
        constraints={},
        agent_name="FinanceAgent",
    )

    out = agent.run(agent_input)

    fallback_errors = [e.message for e in out.errors if e.code == "LLM_FALLBACK"]
    if fallback_errors:
        pytest.skip(f"Groq API unavailable/rate-limited during live benchmark: {fallback_errors[0]}")

    tools_used = set(out.metrics.get("tool_execution_summary", {}).get("tools_used", []))

    assert out.agent_name == "FinanceAgent"
    assert out.status in ("completed", "partial"), f"Failed with errors: {out.errors}"
    assert case["expected_tools"].issubset(tools_used), (
        f"Expected {case['expected_tools']}, but LLM called {tools_used}. Errors: {out.errors}"
    )
    assert len(out.findings) >= 1
    assert "historical_financials" in out.data