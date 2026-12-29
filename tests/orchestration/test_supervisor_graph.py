from langgraph.checkpoint.memory import MemorySaver

from app.contracts.agent_output import AgentOutput
from app.contracts.optimization_contracts import OptimizationOutput, Scenario
from app.contracts.prediction_contracts import PredictionOutput
from app.contracts.supervisor_schemas import BusinessRequest, Task
from app.orchestration.run_supervisor import stream_supervisor
from app.orchestration.supervisor_graph import (
    build_initial_state,
    build_supervisor_graph,
    get_supervisor_mermaid,
)

EXPECTED_NODES = [
    "resolve_memory",
    "understand_request",
    "plan_tasks",
    "route_tasks",
    "execute_agents",
    "post_execution",
    "aggregate_response",
    "save_memory",
]


def test_supervisor_graph_contains_expected_nodes():
    graph = build_supervisor_graph(llm=None)
    node_names = set(graph.get_graph().nodes.keys())
    for expected in EXPECTED_NODES:
        assert expected in node_names


def test_get_supervisor_mermaid_renders_workflow():
    mermaid = get_supervisor_mermaid()
    assert isinstance(mermaid, str)
    assert "-->" in mermaid
    for expected in EXPECTED_NODES:
        assert expected in mermaid


def test_graph_happy_path_with_agents_prediction_optimization_and_memory():
    saved_payloads = []

    class FakeMemoryManager:
        def save_workflow_memory(self, state):
            saved_payloads.append(state)
            return ["mem-1"]

    def fake_understand(llm, user_query):
        return BusinessRequest(
            user_query=user_query,
            objective="Analyze finance, forecast demand, and optimize budget.",
            departments=["Finance"],
            requires_prediction=True,
            requires_optimization=True,
        )

    def fake_plan(llm, request, available_agents=None):
        return [
            Task(
                task_id="F1",
                description="Analyze Q4 margin.",
                required_capability="profit_margin_calculation",
            )
        ]

    def fake_execute(tasks, request, request_id, max_workers, state):
        out = AgentOutput(
            request_id=request_id,
            task_id="F1",
            agent_name="FinanceAgent",
            status="completed",
            summary="Net profit margin is 26.8%.",
        )
        state["agent_results"]["F1"] = out
        state["execution_plan"][0]["status"] = "completed"
        return {"F1": out}

    def fake_prediction(pred_input):
        return PredictionOutput(
            request_id=pred_input.request_id,
            status="completed",
        )

    def fake_optimization(opt_input):
        return OptimizationOutput(
            request_id=opt_input.request_id,
            status="completed",
            scenarios=[
                Scenario(
                    scenario_id="S1",
                    name="Balanced",
                    description="Balanced budget plan.",
                    feasible=True,
                )
            ],
            recommended_scenario_id="S1",
        )

    graph = build_supervisor_graph(
        llm=object(),
        prediction_component=fake_prediction,
        optimization_engine=fake_optimization,
        memory_manager=FakeMemoryManager(),
        understand_fn=fake_understand,
        plan_fn=fake_plan,
        execute_fn=fake_execute,
    )

    result = graph.invoke(build_initial_state("Full Q4 review."))

    assert result["final_response_data"]["workflow_status"] == "completed"
    assert result["selected_agents"] == ["FinanceAgent"]
    assert result["prediction_results"]["status"] == "completed"
    assert result["optimization_results"]["status"] == "completed"
    assert result["memory_context"]["saved_memory_ids"] == ["mem-1"]
    assert len(saved_payloads) == 1
    assert result["errors"] == []


def test_graph_conditional_edge_short_circuits_on_understanding_failure():
    called = {"plan": False, "route": False, "execute": False, "post": False}

    def failing_understand(llm, user_query):
        raise RuntimeError("LLM down")

    def track_plan(**kwargs):
        called["plan"] = True
        return []

    def track_route(tasks):
        called["route"] = True
        return tasks

    def track_execute(**kwargs):
        called["execute"] = True
        return {}

    def track_post(**kwargs):
        called["post"] = True
        return kwargs["state"]

    graph = build_supervisor_graph(
        llm=object(),
        understand_fn=failing_understand,
        plan_fn=track_plan,
        route_fn=track_route,
        execute_fn=track_execute,
        post_execution_fn=track_post,
    )

    result = graph.invoke(build_initial_state("Test query"))

    assert not any(called.values())
    assert "request" not in result
    assert "execution_plan" not in result
    assert result["final_response_data"]["workflow_status"] == "failed"
    assert any("Request understanding error" in e for e in result["errors"])


def test_graph_conditional_edge_short_circuits_on_planning_failure():
    called = {"route": False, "execute": False, "post": False}

    def fake_understand(llm, user_query):
        return BusinessRequest(
            user_query=user_query,
            objective="Analyze finance.",
            departments=["Finance"],
        )

    def failing_plan(**kwargs):
        raise RuntimeError("Invalid plan")

    def track_route(tasks):
        called["route"] = True
        return tasks

    def track_execute(**kwargs):
        called["execute"] = True
        return {}

    def track_post(**kwargs):
        called["post"] = True
        return kwargs["state"]

    graph = build_supervisor_graph(
        llm=object(),
        understand_fn=fake_understand,
        plan_fn=failing_plan,
        route_fn=track_route,
        execute_fn=track_execute,
        post_execution_fn=track_post,
    )

    result = graph.invoke(build_initial_state("Test query"))

    assert not any(called.values())
    assert result["final_response_data"]["workflow_status"] == "failed"
    assert any("Task planning error" in e for e in result["errors"])


def test_stream_supervisor_yields_nodes_in_order(monkeypatch):
    import importlib

    sup_mod = importlib.import_module("app.orchestration.run_supervisor")

    monkeypatch.setattr(
        sup_mod,
        "understand_request",
        lambda llm, user_query: BusinessRequest(
            user_query=user_query,
            objective="Analyze finance.",
            departments=["Finance"],
        ),
    )
    monkeypatch.setattr(
        sup_mod,
        "create_execution_plan",
        lambda llm, request, available_agents=None: [],
    )

    events = list(stream_supervisor(llm=object(), user_query="Analyze finance."))
    node_order = [name for name, _, _ in events]

    assert node_order == EXPECTED_NODES
    final_state = events[-1][2]
    assert "final_response_data" in final_state


def test_supervisor_graph_with_memory_saver_checkpointer():
    checkpointer = MemorySaver()

    def fake_understand(llm, user_query):
        return BusinessRequest(
            user_query=user_query,
            objective="Analyze finance.",
            departments=["Finance"],
        )

    def fake_plan(llm, request, available_agents=None):
        return [
            Task(
                task_id="F1",
                description="Analyze margin.",
                required_capability="profit_margin_calculation",
            )
        ]

    def fake_execute(tasks, request, request_id, max_workers, state):
        out = {
            "request_id": request_id,
            "task_id": "F1",
            "agent_name": "FinanceAgent",
            "status": "completed",
            "summary": "Margin is 25%.",
        }
        state["agent_results"]["F1"] = out
        state["execution_plan"][0]["status"] = "completed"
        return {"F1": out}

    graph = build_supervisor_graph(
        llm=object(),
        checkpointer=checkpointer,
        understand_fn=fake_understand,
        plan_fn=fake_plan,
        execute_fn=fake_execute,
    )

    config = {"configurable": {"thread_id": "test-thread-1"}}
    result = graph.invoke(build_initial_state("Check margin."), config=config)

    assert result["final_response_data"]["workflow_status"] == "completed"
    saved_snapshot = graph.get_state(config)
    assert saved_snapshot.values["final_response_data"]["workflow_status"] == "completed"
    assert saved_snapshot.values["selected_agents"] == ["FinanceAgent"]


def test_compiled_graph_can_be_reused_across_multiple_requests():
    def fake_understand(llm, user_query):
        return BusinessRequest(
            user_query=user_query,
            objective=f"Objective for {user_query}",
            departments=["Finance"],
        )

    def fake_plan(llm, request, available_agents=None):
        return []

    graph = build_supervisor_graph(
        llm=object(),
        understand_fn=fake_understand,
        plan_fn=fake_plan,
    )

    first = graph.invoke(build_initial_state("Query 1"))
    second = graph.invoke(build_initial_state("Query 2"))

    assert first["request_id"] != second["request_id"]
    assert first["request"]["objective"] == "Objective for Query 1"
    assert second["request"]["objective"] == "Objective for Query 2"


def test_graph_short_circuits_out_of_scope_without_planning_or_saving_memory():
    called = {"plan": False, "route": False, "execute": False, "post": False, "save": False}

    class FakeMemoryManager:
        def save_workflow_memory(self, state):
            called["save"] = True
            return ["should-not-save"]

    def fake_understand(llm, user_query):
        return BusinessRequest(
            user_query=user_query,
            objective="",
            intent_type="out_of_scope",
            direct_response="This request is outside BASEER's business domain.",
        )

    graph = build_supervisor_graph(
        llm=object(),
        memory_manager=FakeMemoryManager(),
        understand_fn=fake_understand,
        plan_fn=lambda **kwargs: (called.__setitem__("plan", True) or []),
        route_fn=lambda tasks: (called.__setitem__("route", True) or tasks),
        execute_fn=lambda **kwargs: (called.__setitem__("execute", True) or {}),
        post_execution_fn=lambda **kwargs: (called.__setitem__("post", True) or kwargs["state"]),
    )

    result = graph.invoke(build_initial_state("What is the recipe for chocolate cake?"))

    assert not any(called.values())
    assert result["final_response_data"]["workflow_status"] == "out_of_scope"
    assert "outside BASEER's business domain" in result["final_response"]
    assert result["errors"] == []


def test_graph_short_circuits_greeting_or_help_without_saving_memory():
    called = {"plan": False, "route": False, "execute": False, "post": False, "save": False}

    class FakeMemoryManager:
        def save_workflow_memory(self, state):
            called["save"] = True
            return ["should-not-save"]

    def fake_understand(llm, user_query):
        return BusinessRequest(
            user_query=user_query,
            objective="",
            intent_type="greeting_or_help",
            direct_response="أهلاً بك في بصير (BASEER)!",
        )

    graph = build_supervisor_graph(
        llm=object(),
        memory_manager=FakeMemoryManager(),
        understand_fn=fake_understand,
        plan_fn=lambda **kwargs: (called.__setitem__("plan", True) or []),
        route_fn=lambda tasks: (called.__setitem__("route", True) or tasks),
        execute_fn=lambda **kwargs: (called.__setitem__("execute", True) or {}),
        post_execution_fn=lambda **kwargs: (called.__setitem__("post", True) or kwargs["state"]),
    )

    result = graph.invoke(build_initial_state("أهلاً إنت مين؟"))

    assert not any(called.values())
    assert result["final_response_data"]["workflow_status"] == "completed"
    assert "BASEER" in result["final_response"]
    assert result["errors"] == []


def test_stream_supervisor_skips_save_memory_when_short_circuited(monkeypatch):
    import importlib

    sup_mod = importlib.import_module("app.orchestration.run_supervisor")

    monkeypatch.setattr(
        sup_mod,
        "understand_request",
        lambda llm, user_query: BusinessRequest(
            user_query=user_query,
            objective="",
            intent_type="needs_clarification",
            direct_response="Which department and timeframe?",
        ),
    )

    events = list(stream_supervisor(llm=object(), user_query="help me"))
    node_order = [name for name, _, _ in events]
    assert node_order == [
        "resolve_memory",
        "understand_request",
        "aggregate_response",
    ]
    assert events[-1][2]["final_response_data"]["workflow_status"] == "needs_clarification"


def test_graph_short_circuits_security_and_unsupported_actions():
    for intent_type in ("security_blocked", "unsupported_action"):
        graph = build_supervisor_graph(
            llm=object(),
            understand_fn=lambda llm, user_query, _it=intent_type: BusinessRequest(
                user_query=user_query,
                objective="",
                intent_type=_it,
                direct_response=f"Blocked: {_it}",
            ),
        )
        result = graph.invoke(build_initial_state("blocked query"))
        assert result["final_response_data"]["workflow_status"] == "out_of_scope"
        assert f"Blocked: {intent_type}" in result["final_response"]
        assert result["errors"] == []
