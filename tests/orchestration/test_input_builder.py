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

if __name__ == "__main__":
    test_extract_agent_data()
    test_build_prediction_input()
    test_build_optimization_input()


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
