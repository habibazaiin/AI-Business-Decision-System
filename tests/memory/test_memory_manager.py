import pytest

from app.contracts.agent_output import AgentOutput
from app.memory.memory_manager import MemoryManager


class FakeWriter:
    def __init__(self):
        self.saved = []

    def write_memory(self, memory):
        self.saved.append(memory)
        return memory.memory_id


def test_save_workflow_memory_uses_real_agent_and_department_names():
    writer = FakeWriter()
    manager = MemoryManager(writer=writer)

    state = {
        "request_id": "req-100",
        "user_query": "Analyze Q4 finance and marketing.",
        "request": {
            "user_query": "Analyze Q4 finance and marketing.",
            "objective": "Improve Q4 ROI.",
            "departments": ["Finance", "Marketing"],
        },
        "agent_results": {
            "T1": AgentOutput(
                request_id="req-100",
                task_id="T1",
                agent_name="FinanceAgent",
                status="completed",
                summary="Net margin is 20%.",
            ),
            "T2": AgentOutput(
                request_id="req-100",
                task_id="T2",
                agent_name="MarketingAgent",
                status="completed",
                summary="ROAS is 3.5x.",
            ),
        },
        "prediction_results": {"request_id": "req-100", "status": "completed"},
        "optimization_results": {"request_id": "req-100", "status": "completed"},
        "final_response_data": {
            "request_id": "req-100",
            "workflow_status": "completed",
            "overview": "All completed.",
        },
    }

    saved_ids = manager.save_workflow_memory(state)

    assert len(saved_ids) == 6
    memory_types = [m.memory_type for m in writer.saved]
    assert "business_request" in memory_types
    assert memory_types.count("department_result") == 2
    assert "prediction" in memory_types
    assert "optimization" in memory_types
    assert "final_summary" in memory_types

    dept_memories = {
        m.metadata["task_id"]: m
        for m in writer.saved
        if m.memory_type == "department_result"
    }
    assert dept_memories["T1"].agent_name == "FinanceAgent"
    assert dept_memories["T1"].department == "Finance"
    assert dept_memories["T1"].memory_id == "req-100_department_result_T1"

    assert dept_memories["T2"].agent_name == "MarketingAgent"
    assert dept_memories["T2"].department == "Marketing"
    assert dept_memories["T2"].memory_id == "req-100_department_result_T2"


def test_multiple_tasks_same_agent_have_distinct_memory_ids():
    writer = FakeWriter()
    manager = MemoryManager(writer=writer)

    state = {
        "request_id": "req-200",
        "user_query": "Analyze campaigns and budget.",
        "request": {
            "user_query": "Analyze campaigns and budget.",
            "objective": "Optimize marketing spend.",
        },
        "agent_results": {
            "T1": {
                "request_id": "req-200",
                "task_id": "T1",
                "agent_name": "MarketingAgent",
                "status": "completed",
                "summary": "Campaign performance analyzed.",
            },
            "T2": {
                "request_id": "req-200",
                "task_id": "T2",
                "agent_name": "MarketingAgent",
                "status": "completed",
                "summary": "Budget allocation recommended.",
            },
        },
    }

    saved_ids = manager.save_workflow_memory(state)
    dept_ids = [mid for mid in saved_ids if "department_result" in mid]
    assert len(dept_ids) == 2
    assert len(set(dept_ids)) == 2


def test_save_workflow_memory_requires_request_id():
    writer = FakeWriter()
    manager = MemoryManager(writer=writer)

    with pytest.raises(ValueError, match="request_id"):
        manager.save_workflow_memory({})
