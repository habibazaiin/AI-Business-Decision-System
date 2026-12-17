from typing import Optional
from app.contracts.supervisor_schemas import Task
from app.orchestration.agent_capability_registry import AGENT_REGISTRY


def find_agent(required_capability: str):

    for agent_name, agent_info in AGENT_REGISTRY.items():

        if required_capability in agent_info["capabilities"]:
            return agent_name

    return None


def route_tasks(tasks: list[Task]):

    routed_tasks = []

    for task in tasks:

        agent_name = find_agent(task.required_capability)

        if agent_name is None:
            raise ValueError(
                f"No agent found for capability: "
                f"{task.required_capability}"
            )

        routed_task = task.model_copy(
            update={"assigned_agent": agent_name}
        )

        routed_tasks.append(routed_task)

    return routed_tasks