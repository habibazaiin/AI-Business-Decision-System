from app.contracts.agent_output import AgentOutput
from app.orchestration.input_builder import extract_agent_data

from app.contracts.supervisor_schemas import BusinessRequest
from app.orchestration.input_builder import build_prediction_input
from app.orchestration.input_builder import build_optimization_input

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