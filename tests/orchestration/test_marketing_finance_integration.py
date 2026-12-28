import importlib
import pytest

from app.contracts.agent_output import AgentOutput
from app.contracts.supervisor_schemas import BusinessRequest, Task
from app.orchestration import execution_coordinator as coordinator
from app.orchestration.run_supervisor import run_supervisor


def test_marketing_and_finance_end_to_end_offline(monkeypatch):
    supervisor_module = importlib.import_module(
        "app.orchestration.run_supervisor"
    )

    captured_inputs = {}
    captured_available_agents = {}

    def mock_understand_request(llm, user_query):
        return BusinessRequest(
            user_query=user_query,
            objective="Evaluate Q4 profitability and optimize marketing budget.",
            constraints={"budget": 100000},
            time_period="2026-10-01 to 2026-12-31",
            departments=["Finance", "Marketing"],
            requires_prediction=False,
            requires_optimization=False,
        )

    def mock_create_execution_plan(llm, request, available_agents=None):
        captured_available_agents["agents"] = available_agents
        return [
            Task(
                task_id="T1",
                description="Analyze Q4 revenue and profit margins.",
                required_capability="revenue_analysis",
                dependencies=[],
            ),
            Task(
                task_id="T2",
                description="Recommend Q1 marketing budget based on Q4 results.",
                required_capability="marketing_budget_recommendations",
                dependencies=["T1"],
            ),
        ]

    def fake_get_agent_executor(agent_name):
        def executor(agent_input):
            captured_inputs[agent_input.task_id] = agent_input

            if agent_name == "FinanceAgent":
                return AgentOutput(
                    request_id=agent_input.request_id,
                    task_id=agent_input.task_id,
                    agent_name="FinanceAgent",
                    status="completed",
                    summary="Q4 net profit margin was 22%.",
                    data={"net_profit": 220000.0},
                    metrics={"net_margin_pct": 22.0},
                )

            if agent_name == "MarketingAgent":
                return AgentOutput(
                    request_id=agent_input.request_id,
                    task_id=agent_input.task_id,
                    agent_name="MarketingAgent",
                    status="completed",
                    summary="Shift 60% of budget to top-ROAS channel.",
                    data={"recommended_split": {"Google": 0.6, "Meta": 0.4}},
                    metrics={"blended_roas": 3.8},
                )

            raise AssertionError(f"Unexpected agent: {agent_name}")

        return executor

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
    monkeypatch.setattr(
        coordinator,
        "get_agent_executor",
        fake_get_agent_executor,
    )

    state = run_supervisor(
        llm=object(),
        user_query="Analyze Q4 finance and recommend marketing budget allocation.",
    )

    assert captured_available_agents["agents"] == {
        "MarketingAgent",
        "FinanceAgent",
        "InventoryAgent",
        "SalesAgent",
    }

    # Both agents received time_period
    assert captured_inputs["T1"].time_period == "2026-10-01 to 2026-12-31"
    assert captured_inputs["T1"].context["time_period"] == "2026-10-01 to 2026-12-31"
    assert captured_inputs["T2"].time_period == "2026-10-01 to 2026-12-31"
    assert captured_inputs["T2"].context["time_period"] == "2026-10-01 to 2026-12-31"

    # Dependent Marketing task received serialized JSON dict of Finance output
    dep_finance = captured_inputs["T2"].context["T1"]
    assert isinstance(dep_finance, dict)
    assert dep_finance["agent_name"] == "FinanceAgent"
    assert dep_finance["metrics"]["net_margin_pct"] == 22.0

    # Execution plan reflects assigned_agent and completed status
    plan_by_id = {task["task_id"]: task for task in state["execution_plan"]}
    assert plan_by_id["T1"]["assigned_agent"] == "FinanceAgent"
    assert plan_by_id["T1"]["status"] == "completed"
    assert plan_by_id["T2"]["assigned_agent"] == "MarketingAgent"
    assert plan_by_id["T2"]["status"] == "completed"

    # Final response aggregates both departments cleanly
    final_data = state["final_response_data"]
    assert final_data["workflow_status"] == "completed"
    assert final_data["pending_components"] == []
    assert len(final_data["department_summaries"]) == 2
    assert state["errors"] == []


def test_unimplemented_departments_recorded_as_pending(monkeypatch):
    supervisor_module = importlib.import_module(
        "app.orchestration.run_supervisor"
    )

    captured_available_agents = {}

    def mock_understand_request(llm, user_query):
        return BusinessRequest(
            user_query=user_query,
            objective="Analyze finance, marketing, sales, and inventory.",
            departments=["Finance", "Marketing", "Sales", "Inventory"],
            requires_prediction=False,
            requires_optimization=False,
        )

    def mock_create_execution_plan(llm, request, available_agents=None):
        captured_available_agents["agents"] = available_agents
        return [
            Task(
                task_id="T1",
                description="Analyze revenue.",
                required_capability="revenue_analysis",
                dependencies=[],
            ),
            Task(
                task_id="T2",
                description="Analyze campaigns.",
                required_capability="campaign_performance_analysis",
                dependencies=[],
            ),
        ]

    def fake_get_agent_executor(agent_name):
        def executor(agent_input):
            return AgentOutput(
                request_id=agent_input.request_id,
                task_id=agent_input.task_id,
                agent_name=agent_name,
                status="completed",
                summary=f"{agent_name} done.",
            )

        return executor

    monkeypatch.setattr(
        supervisor_module,
        "get_implemented_agents",
        lambda: {"MarketingAgent", "FinanceAgent", "InventoryAgent"},
    )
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
    monkeypatch.setattr(
        coordinator,
        "get_agent_executor",
        fake_get_agent_executor,
    )

    state = run_supervisor(
        llm=object(),
        user_query="Full business review across all departments.",
    )

    assert captured_available_agents["agents"] == {
        "MarketingAgent",
        "FinanceAgent",
        "InventoryAgent",
    }
    assert state["pending_components"] == ["SalesAgent"]
    assert state["final_response_data"]["workflow_status"] == "partial"
    assert state["final_response_data"]["pending_components"] == [
        "SalesAgent",
    ]
    assert len(state["final_response_data"]["department_summaries"]) == 2
    assert state["errors"] == []


def test_real_finance_and_marketing_agent_classes_integration(
    monkeypatch,
    tmp_path,
):
    from unittest.mock import MagicMock

    try:
        from app.agents.finance.agent import FinanceAgent
        from app.agents.marketing.agent import MarketingAgent
        from app.agents.marketing.harness import HarnessResult
    except ImportError:
        pytest.skip(
            "MarketingAgent or FinanceAgent implementation not present on this branch"
        )

    supervisor_module = importlib.import_module(
        "app.orchestration.run_supervisor"
    )

    # Create a minimal valid CSV for the real deterministic FinanceAgent
    csv_file = tmp_path / "finance_test.csv"
    csv_file.write_text(
        "\n".join([
            "transaction_id,date,product_id,product_name,category,revenue,product_cost,shipping_cost,marketing_cost,operational_cost,discounts,budget,units_sold",
            "TXN_1,2026-10-15,PROD_001,Widget A,Electronics,10000,4000,500,1000,500,500,5000,10",
            "TXN_2,2026-11-10,PROD_002,Widget B,Electronics,15000,6000,700,1500,800,500,6000,15",
        ]),
        encoding="utf-8",
    )

    # Real FinanceAgent (deterministic mode, no DB/LLM calls)
    real_finance_agent = FinanceAgent(use_llm=False)

    # Real MarketingAgent with mocked LLM + Harness (no OpenRouter call)
    mock_marketing_llm = MagicMock()
    mock_marketing_harness = MagicMock()
    mock_marketing_harness.run.return_value = HarnessResult(
        final_response="Channel Google achieved ROAS of 3.5.",
        tool_calls=[
            {
                "tool_call_id": "call_1",
                "tool_name": "compare_marketing_channels",
                "arguments": {},
                "result": {"status": "success"},
            }
        ],
        iterations=1,
    )
    mock_marketing_llm.with_structured_output.return_value.invoke.return_value = {
        "request_id": "ignored",
        "task_id": "ignored",
        "agent_name": "ignored",
        "status": "completed",
        "summary": "Google delivered the strongest ROAS (3.5).",
        "data": {},
        "findings": [],
        "metrics": {"google_roas": 3.5},
        "assumptions": [],
        "risks": [],
        "recommendations": [],
        "errors": [],
    }
    real_marketing_agent = MarketingAgent(
        llm=mock_marketing_llm,
        harness=mock_marketing_harness,
    )

    def mock_understand_request(llm, user_query):
        return BusinessRequest(
            user_query=user_query,
            objective="Analyze Q4 finances and compare marketing channels.",
            time_period="2026-10-01 to 2026-12-31",
            departments=["Finance", "Marketing"],
        )

    def mock_create_execution_plan(llm, request, available_agents=None):
        return [
            Task(
                task_id="T1",
                description="Analyze revenue and profit margin for 2026-10-01 to 2026-12-31.",
                required_capability="revenue_analysis",
                dependencies=[],
            ),
            Task(
                task_id="T2",
                description="Compare marketing channels using Q4 finance context.",
                required_capability="channel_performance_comparison",
                dependencies=["T1"],
            ),
        ]

    def fake_get_agent_executor(agent_name):
        if agent_name == "FinanceAgent":
            return lambda agent_input: real_finance_agent.run(
                agent_input.model_copy(
                    update={"data_references": [str(csv_file)]}
                )
            )
        if agent_name == "MarketingAgent":
            return real_marketing_agent.run
        raise AssertionError(f"Unexpected agent: {agent_name}")

    monkeypatch.setattr(
        supervisor_module,
        "get_implemented_agents",
        lambda: {"MarketingAgent", "FinanceAgent", "InventoryAgent"},
    )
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
    monkeypatch.setattr(
        coordinator,
        "get_agent_executor",
        fake_get_agent_executor,
    )

    state = run_supervisor(
        llm=object(),
        user_query="Analyze revenue from 2026-10-01 to 2026-12-31 and compare marketing channels.",
    )

    assert state["errors"] == []
    assert state["final_response_data"]["workflow_status"] == "completed"
    summaries = {
        s["agent_name"]: s
        for s in state["final_response_data"]["department_summaries"]
    }
    assert set(summaries.keys()) == {"FinanceAgent", "MarketingAgent"}
    assert summaries["FinanceAgent"]["status"] == "completed"
    assert summaries["FinanceAgent"]["metrics"]["pnl"]["total_revenue"] > 0
    assert summaries["MarketingAgent"]["status"] == "completed"
    assert summaries["MarketingAgent"]["metrics"]["google_roas"] == 3.5

    # Confirm MarketingAgent harness received clean JSON dict of real Finance output
    harness_call_input = mock_marketing_harness.run.call_args.kwargs["agent_input"]
    assert isinstance(harness_call_input.context["T1"], dict)
    assert harness_call_input.context["T1"]["agent_name"] == "FinanceAgent"
    assert harness_call_input.time_period == "2026-10-01 to 2026-12-31"


def test_real_inventory_agent_integration_through_supervisor(monkeypatch):
    import json
    from unittest.mock import MagicMock
    from langchain_core.messages import ToolMessage

    try:
        from app.agents.inventory.agent import InventoryAgent
    except ImportError:
        pytest.skip("InventoryAgent implementation not present on this branch")

    from app.orchestration import agent_executor_registry as registry

    supervisor_module = importlib.import_module(
        "app.orchestration.run_supervisor"
    )

    fake_graph = MagicMock()
    fake_graph.invoke.return_value = {
        "messages": [
            ToolMessage(
                content=json.dumps({
                    "record_count": 2,
                    "results": [
                        {"product_id": "PROD_001", "status": "stockout_risk"},
                        {"product_id": "PROD_002", "status": "healthy"},
                    ],
                }),
                name="stockout_detection_tool",
                tool_call_id="call_inv_1",
            )
        ]
    }
    real_inventory_agent = InventoryAgent(graph=fake_graph)

    monkeypatch.setattr(
        registry,
        "_get_inventory_agent",
        lambda: real_inventory_agent,
    )
    monkeypatch.setattr(
        supervisor_module,
        "understand_request",
        lambda llm, user_query: BusinessRequest(
            user_query=user_query,
            objective="Detect stockout risks.",
            departments=["Inventory"],
        ),
    )
    monkeypatch.setattr(
        supervisor_module,
        "create_execution_plan",
        lambda llm, request, available_agents=None: [
            Task(
                task_id="I1",
                description="Detect current and upcoming stockout risks.",
                required_capability="stockout_detection",
                dependencies=[],
            )
        ],
    )

    state = run_supervisor(
        llm=object(),
        user_query="Check stockout risks across warehouses.",
    )

    assert state["errors"] == []
    assert state["final_response_data"]["workflow_status"] == "completed"
    summaries = state["final_response_data"]["department_summaries"]
    assert len(summaries) == 1
    assert summaries[0]["agent_name"] == "InventoryAgent"
    assert summaries[0]["task_id"] == "I1"
    assert summaries[0]["status"] == "completed"
    assert summaries[0]["metrics"]["record_count"] == 2


def test_real_sales_agent_integration_through_supervisor(monkeypatch):
    import json

    try:
        from app.agents.sales import agent as sales_agent_module
        from app.agents.sales.agent import SalesAgent
    except ImportError:
        pytest.skip("SalesAgent implementation not present on this branch")

    from app.orchestration import agent_executor_registry as registry

    supervisor_module = importlib.import_module(
        "app.orchestration.run_supervisor"
    )

    captured_dates = {}

    def fake_sales_performance_tool(
        start_date=None,
        end_date=None,
        order_status="completed",
        engine=None,
    ):
        captured_dates["start_date"] = start_date
        captured_dates["end_date"] = end_date
        return json.dumps({
            "total_orders": 120,
            "net_revenue": 450000.0,
            "avg_order_value": 3750.0,
            "discount_rate_pct": 5.2,
        })

    monkeypatch.setattr(
        sales_agent_module,
        "sales_performance_tool",
        fake_sales_performance_tool,
    )

    real_sales_agent = SalesAgent(engine=object())

    monkeypatch.setattr(
        registry,
        "_get_sales_agent",
        lambda: real_sales_agent,
    )
    monkeypatch.setattr(
        supervisor_module,
        "understand_request",
        lambda llm, user_query: BusinessRequest(
            user_query=user_query,
            objective="Evaluate Q4 2026 sales KPIs.",
            time_period="Q4 2026",
            departments=["Sales"],
        ),
    )
    monkeypatch.setattr(
        supervisor_module,
        "create_execution_plan",
        lambda llm, request, available_agents=None: [
            Task(
                task_id="S1",
                description="Analyze Q4 2026 sales performance.",
                required_capability="sales_performance_analysis",
                dependencies=[],
            )
        ],
    )

    state = run_supervisor(
        llm=object(),
        user_query="Analyze Q4 2026 sales performance and compare marketing channels",
    )

    assert state["errors"] == []
    assert captured_dates == {
        "start_date": "2026-10-01",
        "end_date": "2026-12-31",
    }
    assert state["final_response_data"]["workflow_status"] == "completed"
    summaries = state["final_response_data"]["department_summaries"]
    assert len(summaries) == 1
    assert summaries[0]["agent_name"] == "SalesAgent"
    assert summaries[0]["task_id"] == "S1"
    assert summaries[0]["status"] == "completed"
    assert "450000.0" in summaries[0]["summary"]
