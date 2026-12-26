"""Pytest harness for SalesAgent routing, contracts, registry integration, and edge cases."""

from __future__ import annotations

import os
from datetime import date, timedelta
import pandas as pd
import pytest
from dotenv import load_dotenv
from pydantic import ValidationError

from app.agents.sales import SalesAgent
from app.agents.sales.analytics import (
    InsufficientHistoricalDataError,
    analyze_demand_forecast,
)
from app.contracts.agent_input import AgentInput
from app.data.db import get_db_engine
from app.data.schemas.sales_forecast_schema import ProductDemandForecast
from app.orchestration.agent_capability_registry import AGENT_REGISTRY

load_dotenv(".env")

requires_db = pytest.mark.skipif(
    not (os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DB_URL")),
    reason="DATABASE_URL or SUPABASE_DB_URL is not configured for live DB integration tests.",
)


@pytest.fixture(scope="module")
def sales_agent() -> SalesAgent:
    return SalesAgent(engine=get_db_engine())


def _make_input(
    task_id: str,
    request: str,
    *,
    context: dict | None = None,
    time_period: dict | None = None,
) -> AgentInput:
    kwargs = dict(
        request_id="req-pytest",
        task_id=task_id,
        task_type="sales_analytics",
        task_description=request,
        user_request=request,
        objective="Verify SalesAgent routing and contracts",
        agent_name="sales_agent",
    )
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
        ("t8", "Show sales performance", {"start_date": "2025-01-01", "end_date": "2025-01-31"}, "sales_performance_tool"),
    ],
)
def test_sales_agent_routes_and_contracts(
    sales_agent: SalesAgent,
    task_id: str,
    request_text: str,
    context: dict | None,
    expected_tool: str,
) -> None:
    agent_input = _make_input(task_id, request_text, context=context)
    output = sales_agent.run(agent_input)

    assert output.status == "completed"
    assert output.request_id == agent_input.request_id
    assert output.task_id == agent_input.task_id
    assert isinstance(output.data, dict)
    assert output.data.get("tool") == expected_tool


@requires_db
def test_sales_agent_structured_demand_forecast(sales_agent: SalesAgent) -> None:
    """Replaced previous OUT_OF_SCOPE rejection test: SalesAgent now provides structured
    per-product demand forecasts with statistical prediction intervals for OR.
    """
    agent_input = _make_input(
        "t9",
        "Forecast demand for next quarter",
        time_period="2025-01-01 to 2025-01-31",
        context={"start_date": "2025-01-01", "end_date": "2025-01-31"},
    )
    output = sales_agent.run(agent_input)

    assert output.status == "completed"
    assert isinstance(output.data, dict)
    assert output.data.get("tool") == "demand_forecasting_tool"

    result = output.data.get("result") or {}
    assert result.get("forecast_period") == "2025-02"
    assert result.get("forecast_granularity") == "monthly"
    assert result.get("warehouse_data_available") is False
    assert result.get("data_gaps")

    forecasts = result.get("forecasts") or []
    assert len(forecasts) > 0
    for item in forecasts:
        validated = ProductDemandForecast.model_validate(item)
        assert validated.forecast_lower_bound <= validated.predicted_demand <= validated.forecast_upper_bound
        assert 0.0 <= validated.forecast_confidence <= 1.0
        assert validated.expected_selling_price > 0
        assert validated.demand_by_region is not None
        assert validated.demand_by_warehouse is None

    assert len(output.findings) > 1
    assert "demand forecast" in output.summary.lower()


@requires_db
def test_sales_agent_handles_insufficient_forecast_history(sales_agent: SalesAgent) -> None:
    agent_input = _make_input(
        "t9_insufficient",
        "Forecast monthly demand",
        context={"start_date": "2025-01-01", "end_date": "2025-01-02"},
    )
    output = sales_agent.run(agent_input)

    assert output.status == "failed"
    codes = [getattr(err, "code", None) for err in (output.errors or [])]
    assert "INSUFFICIENT_HISTORICAL_DATA" in codes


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
            expected_selling_price=50.0,
        )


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
        daily_df=df_no_wh,
    )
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
        daily_df=df_with_wh,
    )
    assert res_with_wh["warehouse_data_available"] is True
    assert res_with_wh["forecasts"][0]["demand_by_warehouse"] is not None

    with pytest.raises(InsufficientHistoricalDataError):
        analyze_demand_forecast(
            start_date=date(2025, 1, 1),
            end_date=date(2025, 1, 2),
            daily_df=df_no_wh.iloc[:2],
        )


@requires_db
def test_sales_agent_handles_invalid_date_range(sales_agent: SalesAgent) -> None:
    agent_input = _make_input(
        "t10",
        "Show sales performance",
        context={"start_date": "2025-01-31", "end_date": "2025-01-01"},
    )
    output = sales_agent.run(agent_input)

    assert output.status == "failed"


def test_sales_agent_registry_entry_if_wired() -> None:
    if "sales_agent" not in AGENT_REGISTRY:
        pytest.skip("sales_agent is not registered in AGENT_REGISTRY yet.")
    entry = AGENT_REGISTRY["sales_agent"]
    assert entry is not None
