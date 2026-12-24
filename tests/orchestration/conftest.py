
import importlib
import pytest

from app.contracts.supervisor_schemas import BusinessRequest


@pytest.fixture
def offline_supervisor(monkeypatch):

    supervisor_module = importlib.import_module(
        "app.orchestration.run_supervisor"
    )

    def mock_understand_request(llm, user_query):

        return BusinessRequest(
            user_query=user_query,
            objective=(
                "Analyze sales performance, forecast demand, "
                "and optimize inventory allocation."
            ),
            constraints={
                "budget": 50000
            },
            time_period="Last six months",
            departments=["SalesAgent", "InventoryAgent"],
            requires_prediction=True,
            requires_optimization=True,
            forecast_targets=["product_A", "product_B"],
            forecast_frequency="monthly",
            decision_variables=["inventory_allocation"],
        )

    def mock_create_execution_plan(llm, request, **kwargs):
        # These tests focus on Prediction and Optimization integration.
        # Department task execution is intentionally excluded.
        return []

    monkeypatch.setattr(
        supervisor_module,
        "understand_request",
        mock_understand_request,
    )

    monkeypatch.setattr(
        supervisor_module,
        "create_execution_plan",
        mock_create_execution_plan,
    )

    return object()
