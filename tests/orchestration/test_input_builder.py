from app.contracts.agent_output import AgentOutput
from app.contracts.supervisor_schemas import BusinessRequest, Task

from app.orchestration.input_builder import (
    build_agent_input,
    extract_agent_data,
    extract_historical_data,
    build_prediction_input,
    build_optimization_input,
)

def test_extract_agent_data():

    sales_output = AgentOutput(
        request_id="test-001",
        task_id="T1",
        agent_name="SalesAgent",
        status="completed",
        summary="Sales analysis completed.",
        data={
            "historical_sales": [100, 200, 300]
        }
    )

    inventory_output = AgentOutput(
        request_id="test-001",
        task_id="T2",
        agent_name="InventoryAgent",
        status="completed",
        summary="Inventory analysis completed.",
        data={
            "current_stock": 500
        }
    )

    agent_results = {
        "T1": sales_output,
        "T2": inventory_output
    }

    result = extract_agent_data(agent_results)

    assert result["SalesAgent"][0]["data"]["historical_sales"] == [100, 200, 300]

    assert result["InventoryAgent"][0]["data"]["current_stock"] == 500

    print("EXTRACT AGENT DATA TEST PASSED!")

def test_build_prediction_input():

    request = BusinessRequest(
        user_query="Predict future product demand.",
        objective="Forecast product demand.",
        time_period="Next 3 months",
        requires_prediction=True
    )

    sales_output = AgentOutput(
        request_id="test-002",
        task_id="T1",
        agent_name="SalesAgent",
        status="completed",
        summary="Sales analysis completed.",
        data={
            "mock_sales_data": [100, 200, 300]
        }
    )

    agent_results = {
        "T1": sales_output
    }

    result = build_prediction_input(
        request=request,
        request_id="test-002",
        agent_results=agent_results
    )

    assert result.request_id == "test-002"
    assert result.objective == "Forecast product demand."
    assert result.time_period == "Next 3 months"
    assert "SalesAgent" in result.agent_results
    assert result.historical_data == {}

    print("BUILD PREDICTION INPUT TEST PASSED!")


def test_build_optimization_input():

    request = BusinessRequest(
        user_query="Optimize inventory and budget allocation.",
        objective="Minimize costs while maintaining stock availability.",
        constraints={
            "budget": 50000,
            "warehouse_capacity": 1000
        },
        requires_optimization=True
    )

    sales_output = AgentOutput(
        request_id="test-003",
        task_id="T1",
        agent_name="SalesAgent",
        status="completed",
        summary="Sales analysis completed.",
        data={
            "mock_sales": [100, 200, 300]
        }
    )

    inventory_output = AgentOutput(
        request_id="test-003",
        task_id="T2",
        agent_name="InventoryAgent",
        status="completed",
        summary="Inventory analysis completed.",
        data={
            "mock_stock": 500
        }
    )

    agent_results = {
        "T1": sales_output,
        "T2": inventory_output
    }

    prediction_results = {
        "forecasts": {
            "Product_A": [350, 400, 450]
        }
    }

    result = build_optimization_input(
        request=request,
        request_id="test-003",
        agent_results=agent_results,
        prediction_results=prediction_results
    )

    assert result.request_id == "test-003"
    assert result.constraints["budget"] == 50000
    assert "SalesAgent" in result.agent_results
    assert "InventoryAgent" in result.agent_results
    assert result.prediction_results == prediction_results

    print("BUILD OPTIMIZATION INPUT TEST PASSED!")


def test_build_agent_input():
    task = Task(
        task_id="T1",
        description="Analyze monthly sales.",
        required_capability="sales_analysis",
        assigned_agent="SalesAgent",
    )

    request = BusinessRequest(
        user_query="Analyze sales performance.",
        objective="Identify sales trends.",
        constraints={"region": "Cairo"},
    )

    context = {"previous_analysis": "Sales increased."}
    data_references = ["sales.csv"]

    result = build_agent_input(
        task=task,
        request=request,
        request_id="test-004",
        context=context,
        data_references=data_references,
    )

    assert result.request_id == "test-004"
    assert result.task_id == "T1"
    assert result.task_type == "sales_analysis"
    assert result.task_description == "Analyze monthly sales."
    assert result.user_request == request.user_query
    assert result.objective == request.objective
    assert result.agent_name == "SalesAgent"
    assert result.context == context
    assert result.data_references == data_references
    assert result.constraints == request.constraints


def test_build_agent_input_default_values():
    task = Task(
        task_id="T1",
        description="Analyze sales.",
        required_capability="sales_analysis",
        assigned_agent="SalesAgent",
    )

    request = BusinessRequest(
        user_query="Analyze sales.",
        objective="Understand sales performance.",
    )

    result = build_agent_input(
        task=task,
        request=request,
        request_id="test-005",
    )

    assert result.context == {}
    assert result.data_references == []


def test_extract_agent_data_multiple_tasks_for_same_agent():
    output_1 = AgentOutput(
        request_id="test-006",
        task_id="T1",
        agent_name="SalesAgent",
        status="completed",
        summary="Sales analysis.",
        data={"total_sales": 1000},
    )

    output_2 = AgentOutput(
        request_id="test-006",
        task_id="T2",
        agent_name="SalesAgent",
        status="completed",
        summary="Sales trends.",
        data={"growth_rate": 0.15},
    )

    result = extract_agent_data({
        "T1": output_1,
        "T2": output_2,
    })

    assert len(result["SalesAgent"]) == 2
    assert result["SalesAgent"][0]["data"]["total_sales"] == 1000
    assert result["SalesAgent"][1]["data"]["growth_rate"] == 0.15


def test_extract_historical_data():
    sales_output = AgentOutput(
        request_id="test-007",
        task_id="T1",
        agent_name="SalesAgent",
        status="completed",
        summary="Sales analysis.",
        data={"historical_data": [100, 200, 300]},
    )

    inventory_output = AgentOutput(
        request_id="test-007",
        task_id="T2",
        agent_name="InventoryAgent",
        status="completed",
        summary="Inventory analysis.",
        data={"current_stock": 500},
    )

    result = extract_historical_data({
        "T1": sales_output,
        "T2": inventory_output,
    })

    assert "SalesAgent" in result
    assert result["SalesAgent"][0]["data"] == [100, 200, 300]
    assert "InventoryAgent" not in result


def test_build_prediction_input_transfers_forecast_settings():
    request = BusinessRequest(
        user_query="Forecast product demand.",
        objective="Predict future demand.",
        time_period="Next 6 months",
        forecast_targets=["product_demand"],
        forecast_frequency="monthly",
        requires_prediction=True,
    )

    result = build_prediction_input(
        request=request,
        request_id="test-008",
        agent_results={},
    )

    assert result.forecast_targets == ["product_demand"]
    assert result.forecast_frequency == "monthly"


def test_build_optimization_input_transfers_decision_variables():
    request = BusinessRequest(
        user_query="Optimize inventory.",
        objective="Minimize inventory costs.",
        constraints={"budget": 50000},
        decision_variables=["order_quantity"],
        requires_optimization=True,
    )

    result = build_optimization_input(
        request=request,
        request_id="test-009",
        agent_results={},
    )

    assert result.decision_variables == ["order_quantity"]
    assert result.constraints == {"budget": 50000}
    assert result.agent_results == {}
    assert result.prediction_results == {}


def test_build_agent_input_forwards_time_period_without_mutating_context():
    task = Task(
        task_id="T1",
        description="Analyze Q4 finances.",
        required_capability="revenue_analysis",
        assigned_agent="FinanceAgent",
    )

    request = BusinessRequest(
        user_query="Analyze Q4 2026 finances.",
        objective="Review Q4 profitability.",
        time_period="2026-10-01 to 2026-12-31",
    )

    original_context = {"product_id": "PROD_001"}

    result = build_agent_input(
        task=task,
        request=request,
        request_id="test-010",
        context=original_context,
    )

    assert result.time_period == "2026-10-01 to 2026-12-31"
    assert result.context["time_period"] == "2026-10-01 to 2026-12-31"
    assert result.context["product_id"] == "PROD_001"
    assert "time_period" not in original_context


def test_build_agent_input_omits_time_period_in_context_when_none():
    task = Task(
        task_id="T1",
        description="Analyze campaigns.",
        required_capability="campaign_performance_analysis",
        assigned_agent="MarketingAgent",
    )

    request = BusinessRequest(
        user_query="Analyze marketing campaigns.",
        objective="Evaluate campaign ROAS.",
    )

    result = build_agent_input(
        task=task,
        request=request,
        request_id="test-011",
    )

    assert result.time_period is None
    assert "time_period" not in result.context


def test_extract_agent_data_preserves_metrics_summary_findings_and_recommendations():
    finance_output = AgentOutput(
        request_id="test-012",
        task_id="T1",
        agent_name="FinanceAgent",
        status="completed",
        summary="Profit margin is 24%.",
        data={},
        metrics={"net_margin_pct": 24.0, "total_revenue": 150000.0},
        findings=[
            {
                "title": "Healthy Margin",
                "description": "Net margin exceeds target.",
                "evidence": ["24% net margin"],
            }
        ],
        recommendations=[
            {
                "action": "Scale top SKU",
                "reason": "Strong profitability",
                "priority": "high",
            }
        ],
    )

    result = extract_agent_data({"T1": finance_output})

    entry = result["FinanceAgent"][0]
    assert entry["task_id"] == "T1"
    assert entry["status"] == "completed"
    assert entry["data"] == {}
    assert entry["summary"] == "Profit margin is 24%."
    assert entry["metrics"]["net_margin_pct"] == 24.0
    assert entry["findings"][0]["title"] == "Healthy Margin"
    assert entry["recommendations"][0]["action"] == "Scale top SKU"


def test_extract_historical_data_reads_monthly_trends_from_metrics():
    finance_output = AgentOutput(
        request_id="test-013",
        task_id="T1",
        agent_name="FinanceAgent",
        status="completed",
        summary="Monthly finance trends.",
        data={},
        metrics={
            "monthly_trends": [
                {"month": "2026-10", "revenue": 10000},
                {"month": "2026-11", "revenue": 12000},
            ]
        },
    )

    result = extract_historical_data({"T1": finance_output})

    assert "FinanceAgent" in result
    assert result["FinanceAgent"][0]["task_id"] == "T1"
    assert result["FinanceAgent"][0]["data"] == [
        {"month": "2026-10", "revenue": 10000},
        {"month": "2026-11", "revenue": 12000},
    ]


def test_build_agent_input_injects_start_and_end_date_for_all_agents():
    cases = [
        ("FinanceAgent", "Q4 2026", "2026-10-01", "2026-12-31"),
        ("MarketingAgent", "2026-10-01 to 2026-12-31", "2026-10-01", "2026-12-31"),
        ("InventoryAgent", "2026-11", "2026-11-01", "2026-11-30"),
        ("SalesAgent", "2026", "2026-01-01", "2026-12-31"),
    ]

    for agent_name, time_period, expected_start, expected_end in cases:
        task = Task(
            task_id=f"T-{agent_name}",
            description=f"Analyze metrics for {agent_name}.",
            required_capability="revenue_analysis",
            assigned_agent=agent_name,
        )
        request = BusinessRequest(
            user_query="Analyze business performance.",
            objective="Evaluate period metrics.",
            time_period=time_period,
        )
        original_context = {"custom_key": "value"}

        result = build_agent_input(
            task=task,
            request=request,
            request_id="test-dates-001",
            context=original_context,
        )

        assert result.context["start_date"] == expected_start
        assert result.context["end_date"] == expected_end
        assert result.context["custom_key"] == "value"
        assert "start_date" not in original_context
        assert "end_date" not in original_context


def test_build_agent_input_preserves_explicit_start_and_end_date():
    task = Task(
        task_id="T1",
        description="Analyze Q4 finances.",
        required_capability="revenue_analysis",
        assigned_agent="FinanceAgent",
    )
    request = BusinessRequest(
        user_query="Analyze Q4 2026 finances.",
        objective="Evaluate finances.",
        time_period="Q4 2026",
    )
    context = {"start_date": "2026-11-01", "end_date": "2026-11-15"}

    result = build_agent_input(
        task=task,
        request=request,
        request_id="test-dates-002",
        context=context,
    )

    assert result.context["start_date"] == "2026-11-01"
    assert result.context["end_date"] == "2026-11-15"


def test_build_agent_input_omits_dates_when_unspecified():
    task = Task(
        task_id="T1",
        description="Analyze campaigns.",
        required_capability="campaign_performance_analysis",
        assigned_agent="MarketingAgent",
    )
    request = BusinessRequest(
        user_query="Analyze marketing campaigns.",
        objective="Evaluate campaign ROAS.",
    )

    result = build_agent_input(
        task=task,
        request=request,
        request_id="test-dates-003",
    )

    assert "start_date" not in result.context
    assert "end_date" not in result.context
