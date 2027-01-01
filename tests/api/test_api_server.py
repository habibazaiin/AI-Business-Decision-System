import json

from fastapi.testclient import TestClient

from app.api import server
from app.api.memory_service import MemoryService


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_line = "{}"
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: "):].strip()
            elif line.startswith("data: "):
                data_line = line[len("data: "):].strip()
        events.append((event_name, json.loads(data_line)))
    return events


def test_health_endpoint():
    client = TestClient(server.app)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert set(body["implemented_agents"]) == {
        "FinanceAgent",
        "MarketingAgent",
        "InventoryAgent",
        "SalesAgent",
    }
    assert "groq" in body["env_status"]
    assert "database" in body["env_status"]
    assert body["context_window"]["max_context_tokens"] == 6000
    assert body["context_window"]["max_query_chars"] == 2000


def test_mermaid_endpoint():
    client = TestClient(server.app)
    res = client.get("/api/graph/mermaid")
    assert res.status_code == 200
    assert "resolve_memory" in res.json()["mermaid"]
    assert "aggregate_response" in res.json()["mermaid"]


def test_memory_workflows_and_decision_endpoints(tmp_path, monkeypatch):
    svc = MemoryService(storage_path=str(tmp_path / "qdrant"))
    monkeypatch.setattr(server, "memory_service", svc)
    try:
        client = TestClient(server.app)
        res = client.get("/api/memory/workflows")
        assert res.status_code == 200
        assert res.json()["workflows"] == []

        dec_res = client.post(
            "/api/workflows/req-test-1/decision",
            json={
                "scenario_id": "SCN-BALANCED",
                "decision": "approved",
                "notes": "Looks solid for Q1.",
                "user_query": "Optimize Q4 budget",
                "objective": "Maximize net profit",
            },
        )
        assert dec_res.status_code == 200
        assert dec_res.json()["decision"]["decision"] == "approved"

        list_res = client.get("/api/memory/workflows")
        workflows = list_res.json()["workflows"]
        assert len(workflows) == 1
        assert workflows[0]["request_id"] == "req-test-1"
        assert workflows[0]["decision_status"] == "approved"

        detail_res = client.get("/api/memory/workflows/req-test-1")
        assert detail_res.status_code == 200
        assert len(detail_res.json()["decisions"]) == 1

        missing_res = client.get("/api/memory/workflows/does-not-exist")
        assert missing_res.status_code == 404
    finally:
        svc.close()


def test_stream_workflow_endpoint_emits_sse_and_preview_scenarios(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEER_LOG_DIR", str(tmp_path))

    def fake_stream(
        llm,
        user_query,
        optimization_engine=None,
        memory_resolver=None,
        memory_manager=None,
        on_task_event=None,
    ):
        state = {
            "request_id": "req-sse-1",
            "user_query": user_query,
            "request": {
                "user_query": user_query,
                "objective": "Analyze Q4 profit.",
                "departments": ["Finance"],
                "constraints": {"budget": 5_000_000},
                "decision_variables": [],
            },
            "execution_plan": [
                {
                    "task_id": "F1",
                    "assigned_agent": "FinanceAgent",
                    "required_capability": "profit_margin_calculation",
                    "dependencies": [],
                    "status": "completed",
                    "description": "Analyze Q4 margin",
                }
            ],
            "agent_results": {
                "F1": {
                    "request_id": "req-sse-1",
                    "task_id": "F1",
                    "agent_name": "FinanceAgent",
                    "status": "completed",
                    "summary": "Net margin reached 26.8%.",
                    "metrics": {
                        "pnl": {
                            "total_revenue": 27_593_559.0,
                            "net_profit": 7_398_852.63,
                        }
                    },
                }
            },
            "optimization_results": {},
            "scenarios": [],
            "pending_components": ["Optimization"],
            "errors": [],
        }
        if on_task_event:
            on_task_event({
                "event": "task_started",
                "task_id": "F1",
                "agent_name": "FinanceAgent",
                "capability": "profit_margin_calculation",
                "dependencies": [],
            })
        yield "plan_tasks", {"execution_plan": state["execution_plan"]}, state
        yield "execute_agents", {"agent_results": state["agent_results"]}, state

    monkeypatch.setattr(server, "get_llm", lambda: object())
    monkeypatch.setattr(server, "stream_supervisor", fake_stream)

    client = TestClient(server.app)
    res = client.post(
        "/api/workflows/stream",
        json={
            "user_query": "Analyze Q4 profit",
            "use_memory": False,
            "preview_scenarios": True,
        },
    )
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]

    events = _parse_sse(res.text)
    names = [name for name, _ in events]
    assert "workflow_started" in names
    assert "task_event" in names
    assert "node_completed" in names
    assert "workflow_completed" in names

    completed_payload = dict(events)["workflow_completed"]
    assert completed_payload["optimization_results"]["status"] == "completed"
    assert len(completed_payload["scenarios"]) == 3
    assert completed_payload["optimization_results"]["recommended_scenario_id"] == "SCN-BALANCED"
    assert "log_file" in completed_payload


def test_stream_workflow_skips_preview_scenarios_for_out_of_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("BASEER_LOG_DIR", str(tmp_path))

    def fake_stream(
        llm,
        user_query,
        optimization_engine=None,
        memory_resolver=None,
        memory_manager=None,
        on_task_event=None,
    ):
        state = {
            "request_id": "req-oos-sse",
            "user_query": user_query,
            "request": {
                "user_query": user_query,
                "objective": "",
                "intent_type": "out_of_scope",
                "direct_response": "Outside BASEER domain.",
                "departments": [],
                "constraints": {},
                "decision_variables": [],
            },
            "agent_results": {},
            "optimization_results": {},
            "scenarios": [],
            "pending_components": [],
            "errors": [],
            "final_response_data": {
                "request_id": "req-oos-sse",
                "workflow_status": "out_of_scope",
                "overview": "Out of Scope",
                "executive_summary": "Outside BASEER domain.",
                "department_summaries": [],
                "pending_components": [],
                "assumptions": [],
                "risks": [],
                "errors": [],
            },
        }
        yield "understand_request", {"request": state["request"]}, state
        yield "aggregate_response", {"final_response_data": state["final_response_data"]}, state

    monkeypatch.setattr(server, "get_llm", lambda: object())
    monkeypatch.setattr(server, "stream_supervisor", fake_stream)

    client = TestClient(server.app)
    res = client.post(
        "/api/workflows/stream",
        json={
            "user_query": "chocolate cake recipe",
            "use_memory": False,
            "preview_scenarios": True,
        },
    )
    assert res.status_code == 200
    events = _parse_sse(res.text)
    completed = dict(events)["workflow_completed"]
    assert completed["final_response_data"]["workflow_status"] == "out_of_scope"
    assert completed["scenarios"] == []
    assert completed["optimization_results"] == {}


def test_stream_workflow_rejects_oversized_query():
    client = TestClient(server.app)
    res = client.post(
        "/api/workflows/stream",
        json={"user_query": "x" * 2050, "use_memory": False},
    )
    assert res.status_code == 400
    assert "too long" in res.json()["detail"].lower()


def test_json_safe_preserves_nested_pydantic_models():
    from app.contracts.agent_output import AgentOutput

    payload = {
        "agent_results": {
            "S1": AgentOutput(
                request_id="req-1",
                task_id="S1",
                agent_name="SalesAgent",
                status="completed",
                summary="Trend analyzed.",
                data={"tool": "revenue_trends_tool", "result": {"series": [{"period": "2017-07", "net_revenue": 1200.0}]}},
                metrics={"periods": 1},
            )
        }
    }
    serialized = server._json_safe(payload)
    assert isinstance(serialized["agent_results"]["S1"], dict)
    assert serialized["agent_results"]["S1"]["agent_name"] == "SalesAgent"
    assert serialized["agent_results"]["S1"]["data"]["result"]["series"][0]["net_revenue"] == 1200.0
    assert serialized["agent_results"]["S1"]["metrics"]["periods"] == 1


def test_logs_endpoints_list_read_and_reject_invalid_filenames(tmp_path, monkeypatch):
    from app.orchestration.workflow_logger import WorkflowTraceLogger

    monkeypatch.setenv("BASEER_LOG_DIR", str(tmp_path))
    trace = WorkflowTraceLogger(user_query="Test logs endpoint", request_id="log-req-1")
    path = trace.start()
    trace.finish(
        final_state={
            "request_id": "log-req-1",
            "final_response_data": {"workflow_status": "completed"},
        }
    )

    client = TestClient(server.app)
    list_res = client.get("/api/logs")
    assert list_res.status_code == 200
    logs = list_res.json()["logs"]
    assert len(logs) == 1
    assert logs[0]["filename"] == path.name
    assert logs[0]["workflow_status"] == "completed"

    detail_res = client.get(f"/api/logs/{path.name}")
    assert detail_res.status_code == 200
    assert detail_res.json()["filename"] == path.name
    assert "Test logs endpoint" in detail_res.json()["content"]

    assert client.get("/api/logs/does-not-exist.log").status_code == 404
    assert client.get("/api/logs/..%5Csecret.log").status_code == 404
    assert client.get("/api/logs/not-a-log.txt").status_code == 404


def test_reoptimize_endpoint_feasible_and_infeasible_flip():
    client = TestClient(server.app)
    agent_results = {
        "F1": {
            "agent_name": "FinanceAgent",
            "status": "completed",
            "metrics": {
                "pnl": {
                    "total_revenue": 500_000.0,
                    "net_profit": 120_000.0,
                    "total_expenses": 380_000.0,
                    "total_operational_cost": 50_000.0,
                    "total_shipping_cost": 20_000.0,
                    "total_marketing_cost": 60_000.0,
                }
            },
            "data": {},
        }
    }

    ok_res = client.post(
        "/api/workflows/req-reopt-1/reoptimize",
        json={
            "budget": 400_000,
            "warehouse_capacity": 500,
            "agent_results": agent_results,
        },
    )
    assert ok_res.status_code == 200
    opt_ok = ok_res.json()["optimization"]
    assert opt_ok["status"] == "completed"
    assert opt_ok["evaluation"]["solver"] == "Google OR-Tools (GLOP)"
    assert len(opt_ok["scenarios"]) == 3
    assert opt_ok["recommended_scenario_id"] == "SCN-BALANCED"

    infeas_res = client.post(
        "/api/workflows/req-reopt-1/reoptimize",
        json={
            "budget": 100,
            "min_revenue": 10_000_000,
            "agent_results": agent_results,
        },
    )
    assert infeas_res.status_code == 200
    opt_infeas = infeas_res.json()["optimization"]
    assert opt_infeas["status"] == "partial"
    assert opt_infeas["recommended_scenario_id"] is None
    assert all(s["solver_status"] == "infeasible" for s in opt_infeas["scenarios"])
