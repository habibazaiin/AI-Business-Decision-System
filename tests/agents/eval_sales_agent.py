from __future__ import annotations

import os
import time
from typing import Any

import pytest
from dotenv import load_dotenv

from app.agents.sales import SalesAgent
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentOutput, Finding

load_dotenv()

requires_db = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="DATABASE_URL is not configured in .env.")

requires_groq = pytest.mark.skipif(
    not os.getenv("GROQ_API_KEY"),
    reason="GROQ_API_KEY is not configured in .env.")

EVAL_SALES_CASES: list[dict[str, Any]] = [
    {
        "id": "eval_ar_perf",
        "task_type": "sales_analytics",
        "objective": "Summarize sales performance for January 2025.",
        "expected_tool": "sales_performance_tool",
    },
    {
        "id": "eval_en_trends",
        "task_type": "sales_analytics",
        "user_request": "Show daily revenue trend from 2025-01-01 to 2025-01-31.",
        "objective": "Analyze daily revenue trend.",
        "expected_tool": "revenue_trends_tool",
    },
    {
        "id": "eval_ar_products",
        "task_type": "sales_analytics",
        "objective": "Evaluate product and category performance.",
        "expected_tool": "product_performance_tool",
    },
    {
        "id": "eval_en_seasonality",
        "task_type": "sales_analytics",
        "user_request": "Show seasonality by day of week for 2025-01-01 to 2025-01-31.",
        "objective": "Detect day-of-week seasonality.",
        "expected_tool": "seasonality_tool",
    },
    {
        # Updated from OUT_OF_SCOPE (expected_tool=None) now that structured OR demand forecasting is wired.
        "id": "eval_ar_demand_forecast",
        "task_type": "demand_forecasting",
        "objective": "Generate structured per-product demand forecasts with statistical intervals for OR.",
        "time_period": "2018-05-01 to 2018-07-31",
        "context": {
            "start_date": "2018-05-01",
            "end_date": "2018-07-31",
            "order_status": "delivered",
        },
        "expected_tool": "demand_forecasting_tool",
    }]


def test_eval_upstream_agent_output_context_serialization(monkeypatch: pytest.MonkeyPatch):
    """Verify upstream AgentOutput in context serializes cleanly without DB/network."""
    monkeypatch.setattr(
        SalesAgent,
        "_select_and_run_tool",
        lambda self, query, filters: (
            "sales_performance_tool",
            {
                "period": {
                    "start_date": filters.get("start_date"),
                    "end_date": filters.get("end_date"),
                },
                "total_revenue": 1000.0,
                "total_orders": 1,
            }))

    upstream_finance_output = AgentOutput(
        request_id="req_eval_sales_ctx",
        task_id="task_fin_prev",
        agent_name="FinanceAgent",
        status="completed",
        summary="Q1 margin targets require strong volume on P001.",
        findings=[
            Finding(
                title="Margin Anchor",
                description="P001 supports target contribution.",
                evidence=["Unit price: 100.0"])
        ])

    agent = SalesAgent()
    agent_input = AgentInput(
        request_id="req_eval_sales_ctx",
        task_id="task_sales_next",
        task_type="sales_analytics",
        task_description="Evaluate sales performance using upstream finance context.",
        user_request="Show sales performance for 2025-01-01 to 2025-01-31",
        objective="Check sales performance with upstream context.",
        time_period="2025-01-01 to 2025-01-31",
        context={
            "task_fin_prev": upstream_finance_output,
            "start_date": "2025-01-01",
            "end_date": "2025-01-31",
        },
        agent_name="sales_agent")

    out = agent.run(agent_input)

    assert out.request_id == "req_eval_sales_ctx"
    assert out.task_id == "task_sales_next"
    assert out.status == "completed"
    assert isinstance(out.summary, str) and out.summary.strip()
    assert isinstance(out.data, dict)
    assert out.data.get("tool") == "sales_performance_tool"
    assert "result" in out.data
    assert isinstance(out.findings, list)


@requires_db
@requires_groq
@pytest.mark.parametrize("case", EVAL_SALES_CASES, ids=[c["id"] for c in EVAL_SALES_CASES])
def test_eval_bilingual_tool_routing_and_shape(case: dict[str, Any]):
    """Evaluate bilingual tool routing, OUT_OF_SCOPE handling, and output contract shape."""
    time.sleep(2)
    agent = SalesAgent()
    agent_input = AgentInput(
        request_id=f"req_{case['id']}",
        task_id=f"task_{case['id']}",
        task_type=case["task_type"],
        task_description=case["objective"],
        user_request=case.get("user_request", case["objective"]),
        objective=case["objective"],
        time_period=case.get("time_period", "2025-01-01 to 2025-01-31"),
        context=case.get(
            "context", {"start_date": "2025-01-01", "end_date": "2025-01-31"}
        ),
        agent_name="sales_agent")

    out = agent.run(agent_input)

    fallback_errors = [
        e.message for e in out.errors if getattr(e, "code", None) == "LLM_FALLBACK"
    ]
    if fallback_errors:
        pytest.skip(f"LLM fallback encountered during eval: {fallback_errors[0]}")

    assert isinstance(out.summary, str) and out.summary.strip()
    assert isinstance(out.findings, list)

    if case["expected_tool"] is None:
        assert out.status == "failed"
        error_codes = [getattr(e, "code", None) for e in out.errors]
        assert "OUT_OF_SCOPE" in error_codes
    else:
        assert out.status in {"completed", "partial"}, f"Failed with errors: {out.errors}"
        assert isinstance(out.data, dict)
        assert out.data.get("tool") == case["expected_tool"]
        assert "result" in out.data
        assert len(out.findings) >= 1

        if case["expected_tool"] == "demand_forecasting_tool":
            result = out.data["result"]
            assert result.get("forecast_period")
            assert result.get("forecast_granularity") in {"daily", "weekly", "monthly"}
            forecasts = result.get("forecasts") or []
            assert len(forecasts) > 0
            for item in forecasts:
                assert (
                    0.0
                    <= item["forecast_lower_bound"]
                    <= item["predicted_demand"]
                    <= item["forecast_upper_bound"]
                )
                assert 0.0 <= item["forecast_confidence"] <= 1.0
                assert item["expected_selling_price"] >= 0.0
