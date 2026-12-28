import importlib

from app.contracts.agent_output import AgentOutput
from app.contracts.supervisor_schemas import BusinessRequest, Task
from app.memory.memory_schemas import (
    BusinessMemory,
    MemoryContext,
    MemorySearchResult,
)
from app.orchestration import execution_coordinator as coordinator
from app.orchestration.run_supervisor import run_supervisor


def test_run_supervisor_resolves_and_saves_memory(monkeypatch):
    supervisor_module = importlib.import_module(
        "app.orchestration.run_supervisor"
    )

    calls = {"resolved": None, "understand_memory": None, "saved_state": None}
    captured_agent_context = {}

    class FakeResolver:
        def resolve(self, query):
            calls["resolved"] = query
            return MemoryContext(
                query=query,
                reference_detected=True,
                resolution_status="resolved",
                selected_request_id="old-req-1",
                resolution_reason="Matched prior finance review.",
                memories=[
                    MemorySearchResult(
                        memory=BusinessMemory(
                            memory_id="old-req-1_final_summary",
                            request_id="old-req-1",
                            memory_type="final_summary",
                            content="Prior Q3 net margin was 18%.",
                            user_query="Analyze Q3 finances.",
                        ),
                        relevance_score=0.91,
                    )
                ],
                total_memories=1,
            )

    class FakeMemoryManager:
        def save_workflow_memory(self, state):
            calls["saved_state"] = state
            return ["mem-1", "mem-2"]

    def mock_understand_request(llm, user_query, memory_context=None):
        calls["understand_memory"] = memory_context
        return BusinessRequest(
            user_query=user_query,
            objective="Compare Q4 with prior Q3 review.",
            departments=["Finance"],
        )

    def mock_create_execution_plan(llm, request, available_agents=None):
        return [
            Task(
                task_id="T1",
                description="Analyze Q4 finances.",
                required_capability="revenue_analysis",
            )
        ]

    def fake_get_agent_executor(agent_name):
        def executor(agent_input):
            captured_agent_context["T1"] = agent_input.context
            return AgentOutput(
                request_id=agent_input.request_id,
                task_id=agent_input.task_id,
                agent_name=agent_name,
                status="completed",
                summary="Q4 net margin rose to 21%.",
            )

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
        user_query="Continue from our previous finance analysis.",
        memory_resolver=FakeResolver(),
        memory_manager=FakeMemoryManager(),
    )

    assert calls["resolved"] == "Continue from our previous finance analysis."
    assert calls["understand_memory"]["resolution_status"] == "resolved"
    assert calls["understand_memory"]["selected_request_id"] == "old-req-1"
    assert "memory_context" in captured_agent_context["T1"]
    assert captured_agent_context["T1"]["memory_context"]["selected_request_id"] == "old-req-1"
    assert calls["saved_state"]["request_id"] == state["request_id"]
    assert calls["saved_state"]["final_response_data"] == state["final_response_data"]
    assert state["memory_context"]["saved_memory_ids"] == ["mem-1", "mem-2"]
    assert state["final_response_data"]["workflow_status"] == "completed"
    assert state["errors"] == []


def test_run_supervisor_handles_memory_failures_gracefully(monkeypatch):
    supervisor_module = importlib.import_module(
        "app.orchestration.run_supervisor"
    )

    class FailingResolver:
        def resolve(self, query):
            raise RuntimeError("Qdrant unavailable")

    class FailingMemoryManager:
        def save_workflow_memory(self, state):
            raise RuntimeError("Write failed")

    monkeypatch.setattr(
        supervisor_module,
        "understand_request",
        lambda llm, user_query: BusinessRequest(
            user_query=user_query,
            objective="Analyze finance.",
            departments=["Finance"],
        ),
    )
    monkeypatch.setattr(
        supervisor_module,
        "create_execution_plan",
        lambda llm, request, available_agents=None: [],
    )

    state = run_supervisor(
        llm=object(),
        user_query="Analyze finance.",
        memory_resolver=FailingResolver(),
        memory_manager=FailingMemoryManager(),
    )

    assert any("Memory resolution error" in e for e in state["errors"])
    assert any("Memory saving error" in e for e in state["errors"])
    assert "final_response_data" in state
