
import importlib
from types import SimpleNamespace

import pytest

from app.orchestration.run_supervisor import run_supervisor


@pytest.fixture
def supervisor_module():
    return importlib.import_module(
        "app.orchestration.run_supervisor"
    )


@pytest.fixture
def mock_request():
    return SimpleNamespace(
        model_dump=lambda: {
            "objective": "Test business objective",
            "requires_prediction": True,
            "requires_optimization": True,
        }
    )


# ==========================================
# 1. Request Understanding Failure
# ==========================================

def test_request_understanding_failure(
    monkeypatch,
    supervisor_module,
):

    def failing_understanding(**kwargs):
        raise RuntimeError("Understanding failed")

    monkeypatch.setattr(
        supervisor_module,
        "understand_request",
        failing_understanding,
    )

    state = run_supervisor(
        llm=object(),
        user_query="Test query",
    )

    assert state["request_id"]
    assert "request" not in state

    assert any(
        "Request understanding error" in error
        and "Understanding failed" in error
        for error in state["errors"]
    )

    assert "execution_plan" not in state
    assert state["final_response_data"]["workflow_status"] == "failed"


# ==========================================
# 2. Task Planning Failure
# ==========================================

def test_task_planning_failure(
    monkeypatch,
    supervisor_module,
    mock_request,
):

    monkeypatch.setattr(
        supervisor_module,
        "understand_request",
        lambda **kwargs: mock_request,
    )

    def failing_planner(**kwargs):
        raise RuntimeError("Planning failed")

    monkeypatch.setattr(
        supervisor_module,
        "create_execution_plan",
        failing_planner,
    )

    state = run_supervisor(
        llm=object(),
        user_query="Test query",
    )

    assert state["request"] is not None

    assert any(
        "Task planning error" in error
        and "Planning failed" in error
        for error in state["errors"]
    )

    assert "selected_agents" not in state


# ==========================================
# 3. Routing Failure
# ==========================================

def test_routing_failure(
    monkeypatch,
    supervisor_module,
    mock_request,
):

    monkeypatch.setattr(
        supervisor_module,
        "understand_request",
        lambda **kwargs: mock_request,
    )

    monkeypatch.setattr(
        supervisor_module,
        "create_execution_plan",
        lambda **kwargs: [],
    )

    def failing_router(tasks):
        raise RuntimeError("Routing failed")

    monkeypatch.setattr(
        supervisor_module,
        "route_tasks",
        failing_router,
    )

    state = run_supervisor(
        llm=object(),
        user_query="Test query",
    )

    assert state["execution_plan"] == []

    assert any(
        "Task routing error" in error
        and "Routing failed" in error
        for error in state["errors"]
    )

    assert "selected_agents" not in state


# ==========================================
# 4. Unexpected Agent Execution Failure
# ==========================================

def test_agent_execution_failure_continues_to_post_execution(
    monkeypatch,
    supervisor_module,
    mock_request,
):

    post_execution_called = False

    monkeypatch.setattr(
        supervisor_module,
        "understand_request",
        lambda **kwargs: mock_request,
    )

    monkeypatch.setattr(
        supervisor_module,
        "create_execution_plan",
        lambda **kwargs: [],
    )

    monkeypatch.setattr(
        supervisor_module,
        "route_tasks",
        lambda tasks: [],
    )

    def failing_execution(**kwargs):
        raise RuntimeError("Agent execution failed")

    def mock_post_execution(**kwargs):
        nonlocal post_execution_called
        post_execution_called = True

    monkeypatch.setattr(
        supervisor_module,
        "execute_tasks",
        failing_execution,
    )

    monkeypatch.setattr(
        supervisor_module,
        "process_post_execution",
        mock_post_execution,
    )

    state = run_supervisor(
        llm=object(),
        user_query="Test query",
    )

    assert post_execution_called is True

    assert any(
        "Agent execution error" in error
        and "Agent execution failed" in error
        for error in state["errors"]
    )


# ==========================================
# 5. Post Execution Failure
# ==========================================

def test_post_execution_failure(
    monkeypatch,
    supervisor_module,
    mock_request,
):

    monkeypatch.setattr(
        supervisor_module,
        "understand_request",
        lambda **kwargs: mock_request,
    )

    monkeypatch.setattr(
        supervisor_module,
        "create_execution_plan",
        lambda **kwargs: [],
    )

    monkeypatch.setattr(
        supervisor_module,
        "route_tasks",
        lambda tasks: [],
    )

    monkeypatch.setattr(
        supervisor_module,
        "execute_tasks",
        lambda **kwargs: {},
    )

    def failing_post_execution(**kwargs):
        raise RuntimeError("Post execution failed")

    monkeypatch.setattr(
        supervisor_module,
        "process_post_execution",
        failing_post_execution,
    )

    state = run_supervisor(
        llm=object(),
        user_query="Test query",
    )

    assert any(
        "Post-execution processing error" in error
        and "Post execution failed" in error
        for error in state["errors"]
    )

    assert state["request_id"]
