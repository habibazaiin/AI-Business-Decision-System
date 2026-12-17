import os
import pytest
from dotenv import load_dotenv

from app.agents.finance.agent import FinanceAgent
from app.agents.finance.analytics import compute_financial_metrics
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import Finding, Recommendation
from app.data.sources.finance_loader import load_budgets_dataframe, load_finance_dataframe

load_dotenv()

pytestmark = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="DATABASE_URL is not configured in .env for Supabase integration tests.",
)


def test_supabase_finance_and_budget_loaders():
    df = load_finance_dataframe(start_date="2026-10-01", end_date="2026-12-13")
    budgets_df = load_budgets_dataframe(start_date="2026-10-01", end_date="2026-12-13")

    assert not df.empty, "Expected financial rows from Supabase for Q4 2026"
    expected_cols = {
        "date",
        "product_id",
        "product_name",
        "category",
        "revenue",
        "product_cost",
        "shipping_cost",
        "packaging_cost",
        "operational_cost",
        "other_operating_cost",
        "marketing_cost",
        "discounts",
    }
    assert expected_cols.issubset(set(df.columns))
    assert (df["revenue"] >= 0).all()

    assert not budgets_df.empty, "Expected departmental budgets from finance.budgets"
    assert set(budgets_df["department"].unique()) == {
        "Marketing",
        "Logistics",
        "Operations",
        "Procurement",
    }


def test_financial_analytics_on_supabase_data():
    df = load_finance_dataframe(start_date="2026-11-01", end_date="2026-11-30")
    budgets_df = load_budgets_dataframe(start_date="2026-11-01", end_date="2026-11-30")

    metrics = compute_financial_metrics(df, budgets_df=budgets_df)
    pnl = metrics["pnl"]

    assert pnl["total_revenue"] > 0
    assert pnl["total_expenses"] > 0
    assert pnl["net_profit"] == round(pnl["total_revenue"] - pnl["total_expenses"], 2)
    assert "by_department" in metrics["budget_analysis"]
    assert len(metrics["product_profitability"]) > 0
    assert len(metrics["monthly_trends"]) == 1


def test_finance_agent_end_to_end_supabase():
    agent = FinanceAgent()
    agent_input = AgentInput(
        request_id="req_fin_001",
        task_id="task_fin_supabase_001",
        task_type="financial_analysis",
        task_description="Analyze Q4 2026 P&L, budget variance, and product profitability.",
        user_request="How is our financial profitability and departmental budget performance in Q4 2026?",
        objective="Evaluate Q4 2026 net profitability and identify budget variances or margin risks.",
        context={
            "start_date": "2026-10-01",
            "end_date": "2026-12-13",
        },
        data_references=[
            "sales.orders",
            "sales.order_items",
            "finance.product_cost_history",
            "finance.expense_transactions",
            "finance.budgets",
            "marketing.campaign_performance",
        ],
    )

    output = agent.run(agent_input)

    assert output.status == "completed"
    assert output.request_id == "req_fin_001"
    assert output.task_id == "task_fin_supabase_001"
    assert output.agent_name == "finance_agent"
    assert output.metrics["pnl"]["total_revenue"] > 0
    assert len(output.findings) >= 3
    assert isinstance(output.findings[0], Finding)
    assert len(output.recommendations) >= 1
    assert isinstance(output.recommendations[0], Recommendation)


def test_finance_agent_single_product_filter_supabase():
    agent = FinanceAgent()
    agent_input = AgentInput(
        request_id="req_fin_002",
        task_id="task_fin_supabase_prod001",
        task_type="product_profitability",
        task_description="Evaluate 2026 profitability for PROD_001.",
        user_request="Is PROD_001 profitable in 2026?",
        objective="Assess unit economics and net margin for PROD_001.",
        context={
            "start_date": "2026-01-01",
            "end_date": "2026-12-13",
            "product_id": "PROD_001",
        },
        data_references=["sales.order_items", "finance.product_cost_history"],
    )

    output = agent.run(agent_input)

    assert output.status == "completed"
    assert output.metrics["pnl"]["total_revenue"] > 0
    assert len(output.metrics["top_products"]) == 1
    assert output.metrics["top_products"][0]["product_id"] == "PROD_001"