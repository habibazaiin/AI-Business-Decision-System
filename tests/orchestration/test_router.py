
import pytest

from app.contracts.supervisor_schemas import Task
from app.orchestration.router import find_agent, route_tasks
from app.orchestration.agent_capability_registry import AGENT_REGISTRY


def test_find_agent_for_all_registered_capabilities():
    for agent_name, agent_info in AGENT_REGISTRY.items():
        for capability in agent_info["capabilities"]:
            assert find_agent(capability) == agent_name


def test_route_tasks_assigns_correct_agents():
    tasks = []

    for agent_name, agent_info in AGENT_REGISTRY.items():
        capability = agent_info["capabilities"][0]

        tasks.append(
            Task(
                task_id=f"T{len(tasks) + 1}",
                description=f"Test {capability}",
                required_capability=capability,
            )
        )

    routed_tasks = route_tasks(tasks)

    assert len(routed_tasks) == len(tasks)

    for original, routed in zip(tasks, routed_tasks):
        expected_agent = find_agent(original.required_capability)

        assert routed.assigned_agent == expected_agent


def test_route_tasks_does_not_modify_original_tasks():
    capability = AGENT_REGISTRY["SalesAgent"]["capabilities"][0]

    task = Task(
        task_id="T1",
        description="Test sales task",
        required_capability=capability,
    )

    routed_tasks = route_tasks([task])

    assert task.assigned_agent is None
    assert routed_tasks[0].assigned_agent == "SalesAgent"

def test_route_tasks_raises_error_for_unknown_capability():
    task = Task(
        task_id="T1",
        description="Unknown task",
        required_capability="unknown_capability",
    )

    with pytest.raises(ValueError, match="No agent found"):
        route_tasks([task])
