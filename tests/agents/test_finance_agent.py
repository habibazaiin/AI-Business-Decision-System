import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from dotenv import load_dotenv

from app.agents.finance.agent import (
    FinanceAgent,
    _extract_tool_error,
    _has_required_core_data,
)
from app.agents.finance.analytics import (
    UNALLOCATED_OVERHEAD_PRODUCT_ID,
    compare_financial_periods,
    compute_financial_metrics,
    resolve_date_range,
    simulate_financial_scenario,
)
from app.agents.finance.tools import FINANCE_TOOL_SCHEMAS, build_finance_tool_executor
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentOutput, Finding, Recommendation
from app.contracts.optimization_contracts import OptimizationOutput, Scenario
from app.contracts.prediction_contracts import PredictionOutput
from app.contracts.supervisor_schemas import BusinessRequest, Task
from app.contracts.workflow_state import BusinessState
from app.data.sources.finance_loader import (
    fetch_inventory_valuation_snapshot,
    fetch_purchase_orders_summary,
    load_budgets_dataframe,
    load_finance_dataframe,
)
from app.orchestration.agent_capability_registry import AGENT_REGISTRY
from app.orchestration.execution_coordinator import execute_tasks
from app.orchestration.post_execution_processor import process_post_execution
from app.orchestration.router import route_tasks

load_dotenv()

requires_db = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="DATABASE_URL is not configured in .env for Supabase integration tests.",
)

requires_groq = pytest.mark.skipif(
    not os.getenv("GROQ_API_KEY"),
    reason="GROQ_API_KEY is not configured in .env for live LLM tool-calling test.",
)


def _sample_finance_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": "2026-11-05",
                "product_id": "PROD_001",
                "product_name": "Alpha",
                "category": "Electronics",
                "order_count": 5,
                "units_sold": 10,
                "gross_revenue": 10000.0,
                "discounts": 1000.0,
                "refunds": 0.0,
                "tax_amount": 0.0,
                "revenue": 9000.0,
                "product_cost": 4000.0,
                "missing_cost_units": 0,
                "has_missing_cost": False,
                "has_unknown_product": False,
                "shipping_cost": 500.0,
                "packaging_cost": 200.0,
                "operational_cost": 1000.0,
                "other_operating_cost": 0.0,
                "unclassified_expense_cost": 0.0,
                "marketing_cost": 800.0,
            },
            {
                "date": "2026-11-20",
                "product_id": "PROD_002",
                "product_name": "Beta",
                "category": "Home",
                "order_count": 5,
                "units_sold": 10,
                "gross_revenue": 5000.0,
                "discounts": 500.0,
                "refunds": 0.0,
                "tax_amount": 0.0,
                "revenue": 4500.0,
                "product_cost": 2000.0,
                "missing_cost_units": 0,
                "has_missing_cost": False,
                "has_unknown_product": False,
                "shipping_cost": 300.0,
                "packaging_cost": 100.0,
                "operational_cost": 500.0,
                "other_operating_cost": 0.0,
                "unclassified_expense_cost": 0.0,
                "marketing_cost": 400.0,
            },
        ]
    )


# ==========================================================================
# Offline Unit Tests — Hand-Verified Accounting & Guardrail Scenarios
# ==========================================================================

def test_1_refund_and_tax_accounting_identity(tmp_path: Path):
    """Gross 1,000 - Discount 100 - Refund 200 = Net Revenue 700; Tax 140 excluded from revenue."""
    csv_file = tmp_path / "refund_case.csv"
    pd.DataFrame(
        [
            {
                "transaction_id": "TXN_R1",
                "date": "2026-11-10",
                "product_id": "PROD_001",
                "revenue": 1000,
                "discounts": 100,
                "refunds": 200,
                "tax_amount": 140,
                "product_cost": 300,
                "shipping_cost": 50,
                "marketing_cost": 50,
                "operational_cost": 100,
                "budget": 600,
            }
        ]
    ).to_csv(csv_file, index=False)

    df = load_finance_dataframe(csv_path=csv_file)
    metrics = compute_financial_metrics(df)
    pnl = metrics["pnl"]

    assert pnl["gross_revenue"] == 1000.0
    assert pnl["total_discounts"] == 100.0
    assert pnl["total_refunds"] == 200.0
    assert pnl["total_tax_amount"] == 140.0
    assert pnl["total_revenue"] == 700.0
    assert pnl["total_expenses"] == 500.0
    assert pnl["net_profit"] == 200.0


def test_2_missing_cogs_flags_unverified_profitability():
    df = _sample_finance_df()
    df.loc[1, "product_cost"] = 0.0
    df.loc[1, "has_missing_cost"] = True
    df.loc[1, "missing_cost_units"] = 10

    metrics = compute_financial_metrics(df)
    assert metrics["cost_coverage"]["profitability_verified"] is False
    assert metrics["cost_coverage"]["missing_cost_units"] == 10
    assert metrics["cost_coverage"]["coverage_pct"] == 50.0
    assert metrics["pnl"]["profitability_verified"] is False
    assert any("Missing COGS" in a for a in metrics["anomalies"])


def test_3_zero_sales_expense_day_preserved_and_excluded_from_products():
    df = _sample_finance_df()
    zero_sales_row = pd.DataFrame(
        [
            {
                "date": "2026-11-10",
                "product_id": UNALLOCATED_OVERHEAD_PRODUCT_ID,
                "product_name": "Unallocated Overhead & Marketing",
                "category": "Overhead",
                "order_count": 0,
                "units_sold": 0,
                "gross_revenue": 0.0,
                "discounts": 0.0,
                "refunds": 0.0,
                "tax_amount": 0.0,
                "revenue": 0.0,
                "product_cost": 0.0,
                "missing_cost_units": 0,
                "has_missing_cost": False,
                "has_unknown_product": False,
                "shipping_cost": 250.0,
                "packaging_cost": 0.0,
                "operational_cost": 3000.0,
                "other_operating_cost": 0.0,
                "unclassified_expense_cost": 0.0,
                "marketing_cost": 2000.0,
            }
        ]
    )
    combined = pd.concat([df, zero_sales_row], ignore_index=True)
    metrics = compute_financial_metrics(combined)

    assert metrics["pnl"]["total_shipping_cost"] == 1050.0
    assert metrics["pnl"]["total_operational_cost"] == 4500.0
    assert metrics["pnl"]["total_marketing_cost"] == 3200.0
    assert metrics["period"]["unique_products"] == 2
    assert all(
        p["product_id"] != UNALLOCATED_OVERHEAD_PRODUCT_ID
        for p in metrics["product_profitability"]
    )


def test_4_product_linked_operational_expense_and_unknown_product_detection():
    df = _sample_finance_df()
    direct_op_row = pd.DataFrame(
        [
            {
                "date": "2026-11-12",
                "product_id": "PROD_GHOST",
                "product_name": "UNKNOWN_PRODUCT",
                "category": "Unknown",
                "order_count": 0,
                "units_sold": 0,
                "gross_revenue": 0.0,
                "discounts": 0.0,
                "refunds": 0.0,
                "tax_amount": 0.0,
                "revenue": 0.0,
                "product_cost": 0.0,
                "missing_cost_units": 0,
                "has_missing_cost": False,
                "has_unknown_product": True,
                "shipping_cost": 0.0,
                "packaging_cost": 0.0,
                "operational_cost": 750.0,
                "other_operating_cost": 150.0,
                "unclassified_expense_cost": 150.0,
                "marketing_cost": 0.0,
            }
        ]
    )
    combined = pd.concat([df, direct_op_row], ignore_index=True)
    metrics = compute_financial_metrics(combined)

    assert metrics["pnl"]["total_operational_cost"] == 2250.0
    assert metrics["data_quality"]["unknown_product_ids"] == ["PROD_GHOST"]
    assert metrics["data_quality"]["unclassified_expense_egp"] == 150.0
    assert any("Unknown product_id" in a for a in metrics["anomalies"])
    assert any("Unclassified expense" in a for a in metrics["anomalies"])


def test_5_overlapping_budgets_and_unmapped_departments_cannot_certify_feasible():
    df = _sample_finance_df()
    budgets_df = pd.DataFrame(
        [
            {"department": "Marketing", "period_start": "2026-11-01", "period_end": "2026-11-30", "allocated_amount": 5000.0},
            {"department": "Procurement", "period_start": "2026-11-01", "period_end": "2026-11-30", "allocated_amount": 50000.0},
            {"department": "Procurement", "period_start": "2026-11-15", "period_end": "2026-11-30", "allocated_amount": 10000.0},
            {"department": "HR", "period_start": "2026-11-01", "period_end": "2026-11-30", "allocated_amount": 20000.0},
        ]
    )
    po_df = pd.DataFrame(
        [{"purchase_order_id": "PO_1", "po_ordered_cost_egp": 40000.0, "po_received_cost_egp": 35000.0}]
    )

    metrics = compute_financial_metrics(
        df,
        budgets_df=budgets_df,
        po_df=po_df,
        query_start_date="2026-11-01",
        query_end_date="2026-11-30",
    )
    ba = metrics["budget_analysis"]
    assert ba["budget_verified"] is False
    assert ba["by_department"]["Procurement"]["status"] == "overlap_unverified"
    assert ba["by_department"]["Procurement"]["variance"] is None
    assert ba["by_department"]["HR"]["status"] == "unavailable"
    assert ba["by_department"]["HR"]["actual"] is None

    sim = simulate_financial_scenario(
        df,
        marketing_change_pct=10.0,
        budgets_df=budgets_df,
        po_df=po_df,
        query_start_date="2026-11-01",
        query_end_date="2026-11-30",
    )
    assert sim["feasibility"]["budget_feasible"] is None
    assert sim["feasibility"]["overall_status"] == "caution"
    assert "Procurement" in sim["feasibility"]["unverified_overlap_departments"]
    assert "HR" in sim["feasibility"]["unavailable_departments"]


def test_6_csv_budget_with_departments_and_no_db_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    csv_file = tmp_path / "dept_budget.csv"
    pd.DataFrame(
        [
            {
                "transaction_id": "TXN_1",
                "date": "2026-11-05",
                "product_id": "PROD_001",
                "department": "Marketing",
                "revenue": 5000,
                "discounts": 500,
                "product_cost": 1000,
                "shipping_cost": 200,
                "marketing_cost": 800,
                "operational_cost": 500,
                "budget": 3000,
            },
            {
                "transaction_id": "TXN_2",
                "date": "2026-11-10",
                "product_id": "PROD_002",
                "department": "Operations",
                "revenue": 4000,
                "discounts": 0,
                "product_cost": 1500,
                "shipping_cost": 300,
                "marketing_cost": 200,
                "operational_cost": 1200,
                "budget": 2500,
            },
        ]
    ).to_csv(csv_file, index=False)

    def _fail_db(*args, **kwargs):
        raise AssertionError("DB must not be called in CSV mode")

    monkeypatch.setattr("app.agents.finance.tools.load_budgets_dataframe", _fail_db)
    monkeypatch.setattr("app.agents.finance.tools.fetch_table_date_coverage", _fail_db)

    metrics_bag: dict = {}
    executor = build_finance_tool_executor(
        execution_metrics=metrics_bag,
        csv_path=str(csv_file),
        default_start_date="2026-11-01",
        default_end_date="2026-11-30",
    )
    executor["get_budget_variance"]()

    ba = metrics_bag["budget_analysis"]
    assert ba["source"] == "csv_budget_column"
    assert ba["total_allocated"] == 5500.0
    assert ba["by_department"]["Marketing"]["status"] == "within_budget"
    assert ba["by_department"]["Operations"]["status"] == "over_budget"

    # Filtered CSV department check
    executor["get_budget_variance"](department="Operations")
    assert set(metrics_bag["budget_analysis"]["by_department"].keys()) == {"Operations"}


def test_7_what_if_conflicts_procurement_independence_and_margin_vs_profit():
    df = _sample_finance_df()
    budgets_df = pd.DataFrame(
        [
            {"department": "Marketing", "period_start": "2026-11-01", "period_end": "2026-11-30", "allocated_amount": 2000.0},
            {"department": "Logistics", "period_start": "2026-11-01", "period_end": "2026-11-30", "allocated_amount": 3000.0},
            {"department": "Operations", "period_start": "2026-11-01", "period_end": "2026-11-30", "allocated_amount": 3000.0},
            {"department": "Procurement", "period_start": "2026-11-01", "period_end": "2026-11-30", "allocated_amount": 10000.0},
        ]
    )
    po_df = pd.DataFrame(
        [{"purchase_order_id": "PO_1", "po_ordered_cost_egp": 9000.0, "po_received_cost_egp": 8000.0}]
    )

    # 1. Multiple discount levers rejected
    assert "error" in simulate_financial_scenario(
        df, target_discount_rate_pct=10.0, discount_change_pct=-20.0
    )
    assert "error" in simulate_financial_scenario(
        df, target_discount_rate_pct=10.0, discount_rate_delta_pts=5.0
    )

    # 2. Mixing revenue_change_pct with price/volume rejected
    assert "error" in simulate_financial_scenario(
        df, revenue_change_pct=10.0, price_change_pct=5.0
    )

    # 3. Impossible reduction (< -100%) rejected
    assert "error" in simulate_financial_scenario(df, marketing_change_pct=-150.0)

    # 4. Procurement stays constant at PO baseline (8,000) when volume changes, unless procurement_change_pct is set
    sim_vol = simulate_financial_scenario(
        df, volume_change_pct=50.0, budgets_df=budgets_df, po_df=po_df
    )
    assert sim_vol["feasibility"]["by_department"]["Procurement"]["simulated_spend"] == 8000.0
    assert "Procurement" in sim_vol["feasibility"]["held_constant_departments"]

    sim_proc = simulate_financial_scenario(
        df, procurement_change_pct=50.0, budgets_df=budgets_df, po_df=po_df
    )
    assert sim_proc["feasibility"]["by_department"]["Procurement"]["simulated_spend"] == 12000.0
    assert sim_proc["feasibility"]["budget_feasible"] is False

    # 5. Thin-margin scenario (profitable=True, margin_healthy=False -> profitability_feasible=False, caution)
    sim_thin = simulate_financial_scenario(df, target_discount_rate_pct=30.0)
    assert sim_thin["feasibility"]["profitable"] is True
    assert sim_thin["feasibility"]["margin_healthy"] is False
    assert sim_thin["feasibility"]["profitability_feasible"] is False
    assert sim_thin["feasibility"]["overall_status"] == "caution"


def test_8_tool_loop_exhaustion_llm_fallback_and_strict_core_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    csv_file = tmp_path / "loop_test.csv"
    pd.DataFrame(
        [
            {
                "transaction_id": "TXN_1",
                "date": "2026-11-10",
                "product_id": "PROD_001",
                "revenue": 5000,
                "discounts": 200,
                "product_cost": 1500,
                "shipping_cost": 200,
                "marketing_cost": 300,
                "operational_cost": 500,
                "budget": 3000,
            }
        ]
    ).to_csv(csv_file, index=False)

    # A. Strict _has_required_core_data (P&L alone does NOT satisfy budget or product tasks)
    assert _has_required_core_data("budget_analysis", {"pnl": {"total_revenue": 100}}) is False
    assert _has_required_core_data("product_profitability", {"pnl": {"total_revenue": 100}}) is False
    assert _has_required_core_data("budget_analysis", {"budget_analysis": {"total_allocated": 100}}) is True
    assert _extract_tool_error('{"error": "boom"}') == "boom"

    # Isolate Groq test path from any GEMINI_API_KEY loaded via .env
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    # B. Tool loop exhaustion -> MUST return status='partial' with MAX_TOOL_ROUNDS_EXCEEDED
    class _FakeEndlessToolClient:
        class _Completions:
            def create(self, **kwargs):
                if kwargs.get("response_format"):
                    content = (
                        '{"summary":"Partial","findings":[],"recommendations":[],'
                        '"assumptions":[],"risks":[]}'
                    )
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
                    )
                tc = SimpleNamespace(
                    id="call_1",
                    function=SimpleNamespace(name="get_pnl_and_trends", arguments="{}"),
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
                )

        def __init__(self):
            self.chat = SimpleNamespace(completions=self._Completions())

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    agent = FinanceAgent(use_llm=True, max_tool_rounds=2)
    monkeypatch.setattr(agent, "_create_groq_client", lambda api_key: _FakeEndlessToolClient())

    req = AgentInput(
        request_id="req_loop",
        task_id="task_loop",
        task_type="financial_analysis",
        task_description="Test loop exhaustion.",
        user_request="Analyze finances.",
        objective="Test max rounds.",
        context={"finance_csv_path": str(csv_file), "start_date": "2026-11-01", "end_date": "2026-11-30"},
        data_references=[str(csv_file)],
        constraints={},
        agent_name="FinanceAgent",
    )
    loop_out = agent.run(req)
    assert loop_out.status == "partial"
    assert any(e.code == "MAX_TOOL_ROUNDS_EXCEEDED" for e in loop_out.errors)
    assert loop_out.metrics["tool_execution_summary"]["final_analysis_received"] is False

    # C. Groq exception -> MUST fall back, record LLM_FALLBACK error, execution_mode, and status='partial'
    def _raise_groq(_api_key):
        raise RuntimeError("Groq 503 unavailable")

    monkeypatch.setattr(agent, "_create_groq_client", _raise_groq)
    fb_out = agent.run(req)
    assert fb_out.status == "partial"
    assert fb_out.metrics["execution_mode"] == "deterministic_fallback"
    assert any(e.code == "LLM_FALLBACK" for e in fb_out.errors)

    # D. Gemini exception -> MUST fall back cleanly without network calls
    import sys

    def _raise_gemini(**kwargs):
        raise RuntimeError("Gemini 503 unavailable")

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setitem(
        sys.modules,
        "langchain_google_genai",
        SimpleNamespace(ChatGoogleGenerativeAI=_raise_gemini),
    )
    gem_fb_out = agent.run(req)
    assert gem_fb_out.status == "partial"
    assert gem_fb_out.metrics["execution_mode"] == "deterministic_fallback"
    assert any(e.code == "LLM_FALLBACK" for e in gem_fb_out.errors)


def test_9_operational_cost_simulation_multiplier():
    """Verify operational_change_pct multiplies operational overhead (catches '-' vs '*' bug)."""
    df = _sample_finance_df()
    # Baseline operational_cost = 1000 + 500 = 1500.0; baseline total_expenses = 9800.0; net_profit = 3700.0
    sim = simulate_financial_scenario(df, operational_change_pct=20.0)

    # +20% on 1500.0 = +300.0 -> total_expenses = 10100.0, net_profit = 3400.0
    assert sim["simulated"]["total_expenses"] == 10100.0
    assert sim["simulated"]["net_profit"] == 3400.0
    assert sim["net_profit_impact"] == -300.0


def test_10_multi_call_tool_history_prevents_overwrite(tmp_path: Path):
    """Verify repeated tool calls (e.g. comparing two simulations or departments) append to history lists."""
    csv_file = tmp_path / "multi_call.csv"
    pd.DataFrame(
        [
            {
                "transaction_id": "TXN_1",
                "date": "2026-11-05",
                "product_id": "PROD_001",
                "product_name": "Alpha",
                "category": "Electronics",
                "department": "Marketing",
                "revenue": 10000,
                "discounts": 1000,
                "product_cost": 4000,
                "shipping_cost": 500,
                "marketing_cost": 800,
                "operational_cost": 1000,
                "budget": 5000,
            },
            {
                "transaction_id": "TXN_2",
                "date": "2026-11-20",
                "product_id": "PROD_002",
                "product_name": "Beta",
                "category": "Home",
                "department": "Operations",
                "revenue": 5000,
                "discounts": 500,
                "product_cost": 2000,
                "shipping_cost": 300,
                "marketing_cost": 400,
                "operational_cost": 500,
                "budget": 3000,
            },
        ]
    ).to_csv(csv_file, index=False)

    metrics_bag: dict = {}
    executor = build_finance_tool_executor(
        execution_metrics=metrics_bag,
        csv_path=str(csv_file),
        default_start_date="2026-11-01",
        default_end_date="2026-11-30",
    )

    # 1. Two what-if simulations in one session
    executor["run_what_if_simulation"](price_change_pct=10.0)
    executor["run_what_if_simulation"](target_discount_rate_pct=15.0)
    assert len(metrics_bag["what_if_simulations"]) == 2
    assert metrics_bag["what_if_simulations"][0]["scope"]["levers"]["price_change_pct"] == 10.0
    assert metrics_bag["what_if_simulations"][1]["scope"]["levers"]["target_discount_rate_pct"] == 15.0
    assert metrics_bag["what_if_simulation"] == metrics_bag["what_if_simulations"][-1]["result"]

    # 2. Two department budget checks in one session (history preserved + department_budgets merged)
    executor["get_budget_variance"](department="Marketing")
    executor["get_budget_variance"](department="Operations")
    assert len(metrics_bag["budget_analyses"]) == 2
    assert metrics_bag["budget_analyses"][0]["scope"]["department"] == "Marketing"
    assert metrics_bag["budget_analyses"][1]["scope"]["department"] == "Operations"
    merged_depts = {
        d["department"] for d in metrics_bag["structured_data"]["department_budgets"]
    }
    assert merged_depts == {"Marketing", "Operations"}

    # 3. Two product P&L runs in one session
    executor["get_pnl_and_trends"](product_id="PROD_001")
    executor["get_pnl_and_trends"](product_id="PROD_002")
    assert len(metrics_bag["pnl_runs"]) == 2
    assert metrics_bag["pnl_runs"][0]["scope"]["product_id"] == "PROD_001"
    assert metrics_bag["pnl_runs"][1]["scope"]["product_id"] == "PROD_002"

    # 4. Two category profitability runs and two period comparisons
    executor["get_product_profitability"](category="Electronics")
    executor["get_product_profitability"](category="Home")
    assert len(metrics_bag["product_profitability_runs"]) == 2

    executor["compare_two_periods"]("2026-11-01", "2026-11-10", "2026-11-11", "2026-11-30")
    executor["compare_two_periods"]("2026-11-01", "2026-11-15", "2026-11-16", "2026-11-30")
    assert len(metrics_bag["period_comparisons"]) == 2


def test_11_orchestrator_capabilities_routing_and_agent_name_alignment(tmp_path: Path):
    """Verify all 8 FinanceAgent registry capabilities route cleanly and preserve agent_name='FinanceAgent'."""
    finance_caps = AGENT_REGISTRY["FinanceAgent"]["capabilities"]
    assert len(finance_caps) == 8

    tasks = [
        Task(
            task_id=f"t_{idx}",
            description=f"Test capability {cap}",
            required_capability=cap,
            assigned_agent=None,
            dependencies=[],
            status="pending",
        )
        for idx, cap in enumerate(finance_caps, start=1)
    ]

    routed = route_tasks(tasks)
    assert all(t.assigned_agent == "FinanceAgent" for t in routed)

    # Verify _has_required_core_data recognizes every registered capability
    full_metrics = {
        "pnl": {"total_revenue": 1000.0},
        "budget_analysis": {"total_allocated": 500.0},
        "top_products": [{"product_id": "PROD_001"}],
        "period_comparison": {"comparison": {}},
        "what_if_simulation": {"simulated": {}},
    }
    for cap in finance_caps:
        assert _has_required_core_data(cap, full_metrics) is True

    # Verify agent_name alignment on AgentOutput
    csv_file = tmp_path / "name_check.csv"
    pd.DataFrame(
        [
            {
                "transaction_id": "TXN_1",
                "date": "2026-11-10",
                "product_id": "PROD_001",
                "revenue": 5000,
                "discounts": 0,
                "product_cost": 2000,
                "shipping_cost": 200,
                "marketing_cost": 300,
                "operational_cost": 500,
                "budget": 4000,
            }
        ]
    ).to_csv(csv_file, index=False)

    agent = FinanceAgent(use_llm=False)
    agent_input = AgentInput(
        request_id="req_align",
        task_id="task_align",
        task_type="profit_margin_calculation",
        task_description="Check net profit margin.",
        user_request="What is our profit margin?",
        objective="Calculate profit margin.",
        context={"finance_csv_path": str(csv_file), "start_date": "2026-11-01", "end_date": "2026-11-30"},
        data_references=[str(csv_file)],
        constraints={},
        agent_name="FinanceAgent",
    )
    out = agent.run(agent_input)
    assert out.agent_name == "FinanceAgent"
    assert out.status == "completed"


def test_12_orchestrator_dag_execution_with_upstream_dependency_and_post_processing(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    End-to-end Orchestrator integration test:
    SalesAgent (mocked) -> FinanceAgent (PostgreSQL path mocked) -> Prediction -> Optimization.
    """
    monkeypatch.setattr(
        "app.agents.finance.agent.load_finance_dataframe",
        lambda **kwargs: _sample_finance_df(),
    )
    monkeypatch.setattr(
        "app.agents.finance.agent.load_budgets_dataframe",
        lambda **kwargs: pd.DataFrame(),
    )
    monkeypatch.setattr(
        "app.agents.finance.agent.fetch_purchase_orders_summary",
        lambda **kwargs: pd.DataFrame(),
    )
    monkeypatch.setattr(
        "app.agents.finance.agent.fetch_table_date_coverage",
        lambda **kwargs: None,
    )

    real_finance_agent = FinanceAgent(use_llm=False)
    executors = __import__(
        "app.orchestration.agent_executor_registry", fromlist=["AGENT_EXECUTORS"]
    ).AGENT_EXECUTORS
    monkeypatch.setitem(executors, "FinanceAgent", real_finance_agent.run)
    monkeypatch.setitem(
        executors,
        "SalesAgent",
        lambda agent_input: AgentOutput(
            request_id=agent_input.request_id,
            task_id=agent_input.task_id,
            agent_name=agent_input.agent_name,
            status="completed",
            summary=f"Mock sales analysis for {agent_input.task_description}",
        ),
    )

    request = BusinessRequest(
        user_query="Analyze Q4 profitability and optimize next month budget.",
        objective="Maximize net profit under budget constraints",
        constraints={
            "start_date": "2026-11-01",
            "end_date": "2026-11-30",
        },
        time_period="Q4 2026",
        departments=["Sales", "Finance"],
        requires_prediction=True,
        requires_optimization=True,
    )

    tasks = [
        Task(
            task_id="task_sales_1",
            description="Analyze sales performance",
            required_capability="sales_performance_analysis",
            assigned_agent=None,
            dependencies=[],
            status="pending",
        ),
        Task(
            task_id="task_finance_1",
            description="Calculate profit margin and budget compliance",
            required_capability="profit_margin_calculation",
            assigned_agent=None,
            dependencies=["task_sales_1"],
            status="pending",
        ),
    ]

    routed_tasks = route_tasks(tasks)
    state: BusinessState = {
        "user_query": request.user_query,
        "request_id": "req_e2e_orch",
        "request": request.model_dump(),
        "execution_plan": [t.model_dump() for t in routed_tasks],
        "agent_results": {},
        "prediction_results": {},
        "optimization_results": {},
        "scenarios": [],
        "pending_components": [],
        "errors": [],
    }

    completed = execute_tasks(
        tasks=routed_tasks,
        request=request,
        request_id="req_e2e_orch",
        state=state,
    )

    assert "task_sales_1" in completed
    assert "task_finance_1" in completed
    fin_out = state["agent_results"]["task_finance_1"]
    assert fin_out.agent_name == "FinanceAgent"
    assert fin_out.status == "completed"
    assert fin_out.metrics["pnl"]["total_revenue"] == 13500.0
    assert "product_unit_economics" in fin_out.data

    def _mock_prediction(pred_input):
        assert "task_finance_1" in pred_input.agent_results
        return PredictionOutput(
            request_id=pred_input.request_id,
            status="completed",
            forecasts={
                "PROD_001": {
                    "target": "PROD_001",
                    "periods": ["2026-12"],
                    "predicted_values": [25.0],
                    "unit": "units",
                }
            },
        )

    def _mock_prediction(pred_input):
        assert any(k in pred_input.agent_results for k in ("FinanceAgent", "task_finance_1"))
        return PredictionOutput(
            request_id=pred_input.request_id,
            status="completed",
            forecasts={
                "PROD_001": {
                    "target": "PROD_001",
                    "periods": ["2026-12"],
                    "predicted_values": [25.0],
                    "unit": "units",
                }
            },
        )

    def _mock_optimization(opt_input):
        assert any(k in opt_input.agent_results for k in ("FinanceAgent", "task_finance_1"))
        return OptimizationOutput(
            request_id=opt_input.request_id,
            status="completed",
            scenarios=[
                Scenario(
                    scenario_id="scen_1",
                    name="Optimal Profit Plan",
                    description="Allocate budget to PROD_001",
                    decisions={"PROD_001_order_qty": 25},
                    objective_value=5200.0,
                    metrics={"expected_profit": 5200.0},
                    feasible=True,
                )
            ],
            recommended_scenario_id="scen_1",
        )

    final_state = process_post_execution(
        state=state,
        request=request,
        prediction_component=_mock_prediction,
        optimization_engine=_mock_optimization,
    )

    assert not final_state["errors"], f"Post-execution errors: {final_state['errors']}"
    assert final_state["prediction_results"]["status"] == "completed"


def test_tool_schema_and_date_resolver():
    start_q4, end_q4, note_q4 = resolve_date_range(user_request="Check profitability")
    assert (start_q4, end_q4) == ("2026-10-01", "2026-12-13")
    assert note_q4 is not None

    sim_schema = next(
        s["function"]["parameters"]["properties"]
        for s in FINANCE_TOOL_SCHEMAS
        if s["function"]["name"] == "run_what_if_simulation"
    )
    for key in (
        "packaging_change_pct",
        "procurement_change_pct",
        "target_discount_rate_pct",
        "discount_rate_delta_pts",
        "target_min_margin_pct",
    ):
        assert key in sim_schema


# ==========================================================================
# Live Supabase & Groq Integration Tests
# ==========================================================================

@requires_db
def test_supabase_finance_budget_and_shared_queries():
    df = load_finance_dataframe(start_date="2017-09-01", end_date="2017-11-21")
    budgets_df = load_budgets_dataframe(start_date="2017-09-01", end_date="2017-11-21")
    inv_df = fetch_inventory_valuation_snapshot(as_of_date="2018-09-03")
    po_df = fetch_purchase_orders_summary(start_date="2017-10-01", end_date="2017-10-31")

    assert not df.empty, "Expected financial rows from Supabase for Sep-Nov 2017"
    assert not budgets_df.empty, "Expected departmental budgets from finance.budgets"
    assert set(budgets_df["department"].unique()) == {
        "administration",
        "inventory",
        "marketing",
        "operations",
        "sales",
    }
    assert not inv_df.empty and inv_df["inventory_capital_egp"].sum() > 0
    assert not po_df.empty and po_df["po_ordered_cost_egp"].sum() > 0


@requires_db
def test_financial_analytics_comparison_and_simulation_supabase():
    df_oct = load_finance_dataframe(start_date="2017-09-01", end_date="2017-09-30")
    df_nov = load_finance_dataframe(start_date="2017-10-01", end_date="2017-10-31")
    budgets_nov = load_budgets_dataframe(start_date="2017-10-01", end_date="2017-10-31")
    po_nov = fetch_purchase_orders_summary(start_date="2017-10-01", end_date="2017-10-31")

    metrics = compute_financial_metrics(
        df_nov,
        budgets_df=budgets_nov,
        po_df=po_nov,
        query_start_date="2017-10-01",
        query_end_date="2017-10-31",
    )
    pnl = metrics["pnl"]
    assert pnl["total_revenue"] > 0
    assert pnl["net_profit"] == round(pnl["total_revenue"] - pnl["total_expenses"], 2)
    assert metrics["budget_analysis"]["procurement_spend_basis"] == "purchase_orders_received"

    comp = compare_financial_periods(df_oct, df_nov)
    assert "net_profit" in comp["comparison"]

    sim = simulate_financial_scenario(df_nov, discount_change_pct=-20.0)
    assert sim["net_profit_impact"] >= 0


@requires_db
def test_finance_agent_deterministic_and_structured_data():
    agent = FinanceAgent(use_llm=False)
    agent_input = AgentInput(
        request_id="req_fin_001",
        task_id="task_fin_supabase_001",
        task_type="financial_analysis",
        task_description="Analyze Sep-Nov 2017 P&L, budget variance, and product unit economics.",
        user_request="How is our financial profitability and budget performance in Sep-Nov 2017?",
        objective="Evaluate Sep-Nov 2017 net profitability and output structured data for ML and OR.",
        context={"start_date": "2017-09-01", "end_date": "2017-11-21"},
        data_references=[
            "sales.orders",
            "sales.order_items",
            "finance.product_cost_history",
            "finance.expense_transactions",
            "finance.budgets",
            "marketing.campaign_performance",
        ],
        constraints={},
        agent_name="FinanceAgent",
    )

    output = agent.run(agent_input)

    assert output.status == "completed"
    assert output.agent_name == "FinanceAgent"
    assert output.metrics["pnl"]["total_revenue"] > 0
    assert len(output.findings) >= 3
    assert isinstance(output.findings[0], Finding)
    assert len(output.recommendations) >= 1
    assert isinstance(output.recommendations[0], Recommendation)
    assert "historical_financials" in output.data
    assert len(output.data["historical_financials"]["daily"]) > 0
    assert len(output.data["historical_financials"]["monthly"]) == 3
    assert "product_unit_economics" in output.data
    assert "unit_contribution_margin" in output.data["product_unit_economics"][0]
    assert "department_budgets" in output.data
    assert len(output.data["department_budgets"]) == 5
    assert "cost_parameters" in output.data
    assert "cost_coverage" in output.data
    assert "data_coverage" in output.data


@requires_db
def test_finance_agent_single_product_filter_supabase():
    agent = FinanceAgent(use_llm=False)
    agent_input = AgentInput(
        request_id="req_fin_002",
        task_id="task_fin_supabase_prod001",
        task_type="product_profitability",
        task_description="Evaluate 2017 profitability for a real product.",
        user_request="Is product 4244733e06e7ecb4970a6e2683c13e61 profitable in 2017?",
        objective="Assess unit economics and net margin for product 4244733e06e7ecb4970a6e2683c13e61.",
        context={
            "start_date": "2017-01-01",
            "end_date": "2017-11-21",
            "product_id": "4244733e06e7ecb4970a6e2683c13e61",
        },
        data_references=["sales.order_items", "finance.product_cost_history"],
        constraints={},
        agent_name="FinanceAgent",
    )

    output = agent.run(agent_input)

    assert output.status == "completed"
    assert len(output.metrics["top_products"]) == 1
    assert output.metrics["top_products"][0]["product_id"] == "4244733e06e7ecb4970a6e2683c13e61"
    assert len(output.data["product_unit_economics"]) == 1


@requires_db
@requires_groq
def test_finance_agent_groq_tool_calling_end_to_end():
    agent = FinanceAgent(use_llm=True)
    agent_input = AgentInput(
        request_id="req_fin_groq_test",
        task_id="task_fin_groq_test",
        task_type="period_comparison_and_simulation",
        task_description="Compare Nov 2026 vs Oct 2026 net profit and simulate cutting discounts by 20%.",
        user_request="Compare November 2026 vs October 2026 net profit and simulate cutting discounts by 20%.",
        objective="Quantify MoM profit change and discount reduction impact.",
        context={
            "period_a_start": "2026-10-01",
            "period_a_end": "2026-10-31",
            "period_b_start": "2026-11-01",
            "period_b_end": "2026-11-30",
        },
        data_references=["sales.orders", "finance.expense_transactions", "finance.budgets"],
        constraints={},
        agent_name="FinanceAgent",
    )

    output = agent.run(agent_input)

    assert output.status in ("completed", "partial"), f"Errors: {output.errors}"
    assert "period_comparison" in output.metrics or "what_if_simulation" in output.metrics
    assert "historical_financials" in output.data
    assert len(output.findings) >= 1
    assert len(output.recommendations) >= 1


def test_13_combined_price_and_volume_and_negative_revenue_floor():
    df = _sample_finance_df()
    # 1. Combined +10% price and +20% volume -> gross_rev * 1.1 * 1.2 = 15000 * 1.32 = 19800
    sim_pv = simulate_financial_scenario(df, price_change_pct=10.0, volume_change_pct=20.0)
    assert sim_pv["simulated"]["gross_revenue"] == 19800.0
    # Variable costs (COGS 6000 + shipping 800 + packaging 300 = 7100) scale by 1.2x -> 8520
    # Fixed costs (operational 1500 + marketing 1200 = 2700) stay constant -> total expenses = 11220
    assert sim_pv["simulated"]["total_expenses"] == 11220.0

    # 2. Extreme discount + refunds exceeding gross revenue -> floored at 0.0 with explicit warning
    sim_floor = simulate_financial_scenario(
        df, target_discount_rate_pct=95.0, revenue_change_pct=-50.0
    )
    assert sim_floor["simulated"]["total_revenue"] >= 0.0
    if sim_floor["simulated"]["total_revenue"] == 0.0:
        assert any("floored at 0.0" in note for note in sim_floor["feasibility"]["notes"])