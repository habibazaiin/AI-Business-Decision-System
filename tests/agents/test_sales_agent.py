"""Pytest harness for SalesAgent routing, contracts, registry integration, and edge cases."""

from __future__ import annotations

import json
import math
import os
from datetime import date, timedelta
import numpy as np
import pandas as pd
import pytest
from dotenv import load_dotenv
from pydantic import ValidationError

from app.agents.sales import (
    SALES_TOOLS,
    SalesAgent,
    demand_forecasting,
    demand_forecasting_tool)
from app.agents.sales.analytics import (
    InsufficientHistoricalDataError,
    analyze_demand_forecast)
from app.contracts.agent_input import AgentInput
from app.data.db import get_db_engine
from app.data.schemas.sales_forecast_schema import ProductDemandForecast
from app.orchestration.agent_capability_registry import AGENT_REGISTRY

load_dotenv(".env")

requires_db = pytest.mark.skipif(
    not (os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DB_URL")),
    reason="DATABASE_URL or SUPABASE_DB_URL is not configured for live DB integration tests.")


@pytest.fixture(scope="module")
def sales_agent() -> SalesAgent:
    return SalesAgent(engine=get_db_engine())


def _make_input(
    task_id: str,
    request: str,
    *,
    context: dict | None = None,
    time_period: dict | None = None) -> AgentInput:
    kwargs = dict(
        request_id="req-pytest",
        task_id=task_id,
        task_type="sales_analytics",
        task_description=request,
        user_request=request,
        objective="Verify SalesAgent routing and contracts",
        agent_name="sales_agent")
    if context is not None:
        kwargs["context"] = context
    if time_period is not None:
        kwargs["time_period"] = time_period
    return AgentInput(**kwargs)


@requires_db
@pytest.mark.parametrize(
    ("task_id", "request_text", "context", "expected_tool"),
    [
        ("t1", "Show sales performance for 2025-01-01 to 2025-01-31", None, "sales_performance_tool"),
        ("t2", "Show daily revenue trend for 2025-01-01 to 2025-01-31", None, "revenue_trends_tool"),
        ("t3", "Analyze product and category performance for 2025-01-01 to 2025-01-31", None, "product_performance_tool"),
        ("t4", "Show top ranked products for 2025-01-01 to 2025-01-31", {"top_n": 5}, "product_rankings_tool"),
        ("t5", "Compare growth 2025-01-16 to 2025-01-31 vs 2025-01-01 to 2025-01-15", None, "sales_growth_tool"),
        ("t6", "Analyze customer segments for 2025-01-01 to 2025-01-31", {"top_n": 5}, "customer_purchases_tool"),
        ("t7", "Show seasonality by day of week for 2025-01-01 to 2025-01-31", None, "seasonality_tool"),
        ("t8", "Show sales performance", {"start_date": "2025-01-01", "end_date": "2025-01-31"}, "sales_performance_tool")])
def test_sales_agent_routes_and_contracts(
    sales_agent: SalesAgent,
    task_id: str,
    request_text: str,
    context: dict | None,
    expected_tool: str) -> None:
    agent_input = _make_input(task_id, request_text, context=context)
    output = sales_agent.run(agent_input)

    assert output.status == "completed"
    assert output.request_id == agent_input.request_id
    assert output.task_id == agent_input.task_id
    assert isinstance(output.data, dict)
    assert output.data.get("tool") == expected_tool


@requires_db
def test_sales_agent_structured_demand_forecast(sales_agent: SalesAgent) -> None:
    """Verify SalesAgent routes demand_forecasting using delivered orders and date range."""
    agent_input = _make_input(
        "t9",
        "Forecast demand for next month",
        time_period="2018-05-01 to 2018-07-31",
        context={
            "start_date": "2018-05-01",
            "end_date": "2018-07-31",
            "order_status": "delivered",
        })
    output = sales_agent.run(agent_input)

    assert output.status == "completed"
    assert isinstance(output.data, dict)
    assert output.data.get("tool") == "demand_forecasting_tool"

    result = output.data.get("result") or {}
    assert result.get("forecast_period") == "2018-08"
    assert result.get("forecast_granularity") == "monthly"
    assert result.get("warehouse_data_available") is False
    assert result.get("data_gaps")

    forecasts = result.get("forecasts") or []
    assert len(forecasts) > 0
    for item in forecasts[:25]:
        validated = ProductDemandForecast.model_validate(item)
        assert validated.forecast_lower_bound <= validated.predicted_demand <= validated.forecast_upper_bound
        assert 0.0 <= validated.forecast_confidence <= 1.0
        assert validated.expected_selling_price > 0
        assert validated.demand_by_region is not None
        assert validated.demand_by_warehouse is None

    assert len(output.findings) > 1
    assert "demand forecast" in output.summary.lower()


@requires_db
def test_demand_forecasting_tool_handles_insufficient_data_without_raising() -> None:
    raw = demand_forecasting_tool(
        start_date="2025-01-01",
        end_date="2025-01-02",
        order_status="completed",
        engine=get_db_engine())
    payload = json.loads(raw)
    assert payload["status"] == "INSUFFICIENT_HISTORICAL_DATA"
    assert payload["error"]["code"] == "INSUFFICIENT_HISTORICAL_DATA"
    assert payload["forecasts"] == []
    assert payload["fallback_used"] is True


@requires_db
def test_sales_agent_handles_insufficient_forecast_history(sales_agent: SalesAgent) -> None:
    agent_input = _make_input(
        "t9_insufficient",
        "Forecast monthly demand",
        context={"start_date": "2025-01-01", "end_date": "2025-01-02"})
    output = sales_agent.run(agent_input)

    assert output.status == "failed"
    codes = [getattr(err, "code", None) for err in (output.errors or [])]
    assert "INSUFFICIENT_HISTORICAL_DATA" in codes


def test_sales_agent_exports_and_tools_backward_compatible() -> None:
    assert len(SALES_TOOLS) == 8
    assert demand_forecasting is demand_forecasting_tool
    assert demand_forecasting_tool in SALES_TOOLS


def test_demand_forecast_normal_short_sparse_and_ridge_paths_offline() -> None:
    # 1. Normal dense series -> default Current_Stat
    start = date(2025, 1, 1)
    normal_rows = [
        {
            "sale_date": start + timedelta(days=i),
            "product_id": "P_DENSE",
            "product_name": "Dense SKU",
            "category": "Electronics",
            "selling_price": 120.0,
            "is_active": True,
            "region": "Cairo",
            "total_quantity": 10 + (i % 7),
            "gross_revenue": (10 + (i % 7)) * 120.0,
            "total_discount": 0.0,
            "net_revenue": (10 + (i % 7)) * 110.0,
            "order_count": 3,
        }
        for i in range(30)
    ]
    res_normal = analyze_demand_forecast(
        start_date=start,
        end_date=start + timedelta(days=29),
        daily_df=pd.DataFrame(normal_rows))
    assert res_normal["model_method"] == "seasonality_aware_damped_trend_residual_interval"
    f_norm = res_normal["forecasts"][0]
    assert 0.0 <= f_norm["forecast_lower_bound"] <= f_norm["predicted_demand"] <= f_norm["forecast_upper_bound"]
    assert f_norm["predicted_demand"] > 0

    # 2. Very short series (5 days) -> simple_mean_fallback
    res_short = analyze_demand_forecast(
        start_date=start,
        end_date=start + timedelta(days=4),
        min_history_days=3,
        daily_df=pd.DataFrame(normal_rows[:5]))
    assert res_short["model_method"] == "statistical_fallback_simple_mean"
    assert any("simple_mean_fallback" in a for a in res_short["assumptions"])
    f_short = res_short["forecasts"][0]
    assert 0.0 <= f_short["forecast_lower_bound"] <= f_short["predicted_demand"] <= f_short["forecast_upper_bound"]

    # 3. Sparse/intermittent series with Ridge requested -> mandatory fallback to Current_Stat
    rng = np.random.default_rng(7)
    sparse_rows = [
        {
            "sale_date": start + timedelta(days=i),
            "product_id": "P_SPARSE",
            "product_name": "Sparse SKU",
            "category": "Accessories",
            "selling_price": 40.0,
            "is_active": True,
            "region": "Alexandria",
            "total_quantity": int(rng.integers(1, 3)) if i in (2, 11, 24) else 0,
            "gross_revenue": 40.0 if i in (2, 11, 24) else 0.0,
            "total_discount": 0.0,
            "net_revenue": 40.0 if i in (2, 11, 24) else 0.0,
            "order_count": 1 if i in (2, 11, 24) else 0,
        }
        for i in range(30)
    ]
    res_sparse = analyze_demand_forecast(
        start_date=start,
        end_date=start + timedelta(days=29),
        model_type="ridge_lag_cal",
        daily_df=pd.DataFrame(sparse_rows))
    assert res_sparse["model_method"] == "statistical_fallback_current_stat"
    assert any("Statistical fallback applied:" in a for a in res_sparse["assumptions"])
    f_sp = res_sparse["forecasts"][0]
    assert math.isfinite(f_sp["predicted_demand"])
    assert 0.0 <= f_sp["forecast_lower_bound"] <= f_sp["predicted_demand"] <= f_sp["forecast_upper_bound"]

    # 4. Long/dense series (75 days) with optional Ridge_LagCal + category filter
    long_rows = [
        {
            "sale_date": start + timedelta(days=i),
            "product_id": "P_LONG",
            "product_name": "Long Dense SKU",
            "category": "Electronics",
            "selling_price": 200.0,
            "is_active": True,
            "region": "Cairo",
            "total_quantity": 8 + (i % 7) + (i // 15),
            "gross_revenue": (8 + (i % 7) + (i // 15)) * 200.0,
            "total_discount": 0.0,
            "net_revenue": (8 + (i % 7) + (i // 15)) * 190.0,
            "order_count": 2,
        }
        for i in range(75)
    ] + sparse_rows
    res_ridge = analyze_demand_forecast(
        start_date=start,
        end_date=start + timedelta(days=74),
        category="Electronics",
        model_type="ridge_lag_cal",
        daily_df=pd.DataFrame(long_rows))
    assert res_ridge["model_method"] == "ridge_lag_calendar"
    assert len(res_ridge["forecasts"]) == 1
    assert res_ridge["forecasts"][0]["product_id"] == "P_LONG"
    f_r = res_ridge["forecasts"][0]
    assert 0.0 <= f_r["forecast_lower_bound"] <= f_r["predicted_demand"] <= f_r["forecast_upper_bound"]


def test_forecast_schema_rejects_invalid_interval() -> None:
    with pytest.raises(ValidationError):
        ProductDemandForecast(
            product_id="PROD_001",
            forecast_period="2027-01",
            forecast_granularity="monthly",
            predicted_demand=100.0,
            forecast_lower_bound=120.0,
            forecast_upper_bound=140.0,
            forecast_confidence=0.85,
            expected_selling_price=50.0)


def test_analyze_demand_forecast_offline_and_conditional_warehouse() -> None:
    start = date(2025, 1, 1)
    rows = []
    for day_offset in range(21):
        d = start + timedelta(days=day_offset)
        rows.append(
            {
                "sale_date": d,
                "product_id": "P_TEST_1",
                "product_name": "Widget A",
                "category": "Widgets",
                "selling_price": 100.0,
                "is_active": True,
                "region": "Cairo" if day_offset % 2 == 0 else "Alexandria",
                "total_quantity": 10 + (day_offset % 5),
                "gross_revenue": (10 + (day_offset % 5)) * 100.0,
                "total_discount": 0.0,
                "net_revenue": (10 + (day_offset % 5)) * 95.0,
                "order_count": 2,
            }
        )
    df_no_wh = pd.DataFrame(rows)
    res_no_wh = analyze_demand_forecast(
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 21),
        forecast_granularity="weekly",
        daily_df=df_no_wh)
    assert res_no_wh["warehouse_data_available"] is False
    assert res_no_wh["forecast_granularity"] == "weekly"
    assert len(res_no_wh["forecasts"]) == 1
    f1 = res_no_wh["forecasts"][0]
    assert f1["demand_by_warehouse"] is None
    assert f1["demand_by_region"] is not None
    assert f1["expected_selling_price"] == 95.0
    assert f1["forecast_lower_bound"] <= f1["predicted_demand"] <= f1["forecast_upper_bound"]

    df_with_wh = df_no_wh.copy()
    df_with_wh["warehouse"] = ["WH_CAI" if i % 3 else "WH_ALX" for i in range(len(df_with_wh))]
    res_with_wh = analyze_demand_forecast(
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 21),
        forecast_granularity="daily",
        daily_df=df_with_wh)
    assert res_with_wh["warehouse_data_available"] is True
    assert res_with_wh["forecasts"][0]["demand_by_warehouse"] is not None

    with pytest.raises(InsufficientHistoricalDataError):
        analyze_demand_forecast(
            start_date=date(2025, 1, 1),
            end_date=date(2025, 1, 2),
            daily_df=df_no_wh.iloc[:2])


@requires_db
def test_sales_agent_handles_invalid_date_range(sales_agent: SalesAgent) -> None:
    agent_input = _make_input(
        "t10",
        "Show sales performance",
        context={"start_date": "2025-01-31", "end_date": "2025-01-01"})
    output = sales_agent.run(agent_input)

    assert output.status == "failed"


def test_sales_agent_registry_entry_if_wired() -> None:
    if "sales_agent" not in AGENT_REGISTRY:
        pytest.skip("sales_agent is not registered in AGENT_REGISTRY yet.")
    entry = AGENT_REGISTRY["sales_agent"]
    assert entry is not None


@requires_db
def test_sales_agent_routes_monthly_revenue_trend_to_revenue_trends(
    sales_agent: SalesAgent) -> None:
    agent_input = _make_input(
        "t_monthly_trend",
        "Show monthly revenue trend",
        context={"start_date": "2018-05-01", "end_date": "2018-07-31"})
    output = sales_agent.run(agent_input)

    assert output.status == "completed"
    assert output.data.get("tool") == "revenue_trends_tool"
    result = output.data.get("result") or {}
    assert result.get("freq") == "monthly"
    assert len(result.get("series") or []) == 3


@requires_db
def test_sales_agent_default_order_status_includes_delivered(
    sales_agent: SalesAgent) -> None:
    # No order_status passed manually -> defaults to ['completed', 'delivered']
    perf_input = _make_input(
        "t_default_delivered_perf",
        "Show sales performance",
        context={"start_date": "2018-05-01", "end_date": "2018-07-31"})
    perf_out = sales_agent.run(perf_input)
    assert perf_out.status == "completed"
    perf_res = perf_out.data.get("result") or {}
    assert perf_res["filters"]["order_status"] == ["completed", "delivered"]
    assert perf_res["total_orders"] > 0

    fc_input = AgentInput(
        request_id="req-default-delivered-fc",
        task_id="t_default_delivered_fc",
        task_type="demand_forecasting",
        task_description="Forecast monthly demand",
        user_request="Forecast monthly demand",
        objective="Verify default delivered status in forecasting",
        context={"start_date": "2018-05-01", "end_date": "2018-07-31"},
        agent_name="SalesAgent")
    fc_out = sales_agent.run(fc_input)
    assert fc_out.status == "completed"
    assert fc_out.data.get("tool") == "demand_forecasting_tool"
    assert len((fc_out.data.get("result") or {}).get("forecasts") or []) > 0


def test_demand_forecasting_horizon_days_mapping_and_notes_offline(
    monkeypatch: pytest.MonkeyPatch) -> None:
    start = date(2025, 1, 1)
    sample_df = pd.DataFrame(
        [
            {
                "sale_date": start + timedelta(days=i),
                "product_id": "P_H1",
                "product_name": "Horizon SKU",
                "category": "Widgets",
                "selling_price": 50.0,
                "is_active": True,
                "region": "Cairo",
                "total_quantity": 5 + (i % 3),
                "gross_revenue": (5 + (i % 3)) * 50.0,
                "total_discount": 0.0,
                "net_revenue": (5 + (i % 3)) * 45.0,
                "order_count": 1,
            }
            for i in range(21)
        ]
    )

    res_daily = analyze_demand_forecast(
        start_date=start,
        end_date=start + timedelta(days=20),
        horizon_days=2,
        daily_df=sample_df)
    assert res_daily["forecast_granularity"] == "daily"
    assert any("horizon_days=2" in a for a in res_daily["assumptions"])

    res_weekly = analyze_demand_forecast(
        start_date=start,
        end_date=start + timedelta(days=20),
        horizon_days=10,
        daily_df=sample_df)
    assert res_weekly["forecast_granularity"] == "weekly"
    assert any("horizon_days=10" in a for a in res_weekly["assumptions"])

    res_explicit = analyze_demand_forecast(
        start_date=start,
        end_date=start + timedelta(days=20),
        forecast_granularity="monthly",
        horizon_days=10,
        daily_df=sample_df)
    assert res_explicit["forecast_granularity"] == "monthly"
    assert any("did not override" in a for a in res_explicit["assumptions"])

    monkeypatch.setattr(
        "app.agents.sales.analytics._load_multi_status",
        lambda *args, **kwargs: sample_df.copy())
    agent = SalesAgent()
    out = agent.run(
        AgentInput(
            request_id="req-horizon-agent",
            task_id="t_horizon_14",
            task_type="demand_forecasting",
            task_description="Forecast product demand",
            user_request="Forecast product demand",
            objective="Verify horizon_days handling",
            constraints={"start_date": "2025-01-01", "end_date": "2025-01-21", "horizon_days": 14},
            agent_name="SalesAgent")
    )
    assert out.status == "completed"
    assert out.data["result"]["forecast_granularity"] == "weekly"
    assert out.metrics["horizon_days_requested"] == 14
    assert "horizon_days=14" in (out.metrics.get("horizon_note") or "")
