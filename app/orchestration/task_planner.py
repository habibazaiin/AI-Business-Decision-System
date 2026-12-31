from app.contracts.supervisor_schemas import (
    BusinessRequest,
    TaskPlan,
)

from app.orchestration.agent_capability_registry import AGENT_REGISTRY
from app.orchestration.llm_config import invoke_structured_llm


def _get_active_registry(available_agents: set[str] | None = None):
    if available_agents is None:
        return AGENT_REGISTRY

    return {
        agent: info
        for agent, info in AGENT_REGISTRY.items()
        if agent in available_agents
    }


def _validate_execution_plan(
    tasks,
    available_agents: set[str] | None = None,
):
    """Validate the generated plan before returning it."""

    active_registry = _get_active_registry(available_agents)

    available_capabilities = {
        capability
        for agent_info in active_registry.values()
        for capability in agent_info["capabilities"]
    }

    task_ids = [task.task_id for task in tasks]

    # Check duplicate task IDs
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("TaskPlan contains duplicate task IDs.")

    task_id_set = set(task_ids)

    for task in tasks:

        # Only registered department capabilities are allowed
        if task.required_capability not in available_capabilities:
            raise ValueError(
                f"Unknown capability: {task.required_capability}"
            )

        # The Router must assign the agent
        if task.assigned_agent is not None:
            raise ValueError(
                f"Task {task.task_id} must have assigned_agent=None."
            )

        # Planner must create pending tasks
        if task.status != "pending":
            raise ValueError(
                f"Task {task.task_id} must have pending status."
            )

        # Check duplicate dependencies
        if len(task.dependencies) != len(set(task.dependencies)):
            raise ValueError(
                f"Task {task.task_id} contains duplicate dependencies."
            )

        for dependency in task.dependencies:

            if dependency not in task_id_set:
                raise ValueError(
                    f"Task {task.task_id} has unknown dependency: {dependency}"
                )

            if dependency == task.task_id:
                raise ValueError(
                    f"Task {task.task_id} cannot depend on itself."
                )

    # Check circular dependencies using DFS
    dependencies_map = {
        task.task_id: task.dependencies
        for task in tasks
    }

    visited = set()
    active = set()

    def has_cycle(task_id):
        if task_id in active:
            return True

        if task_id in visited:
            return False

        active.add(task_id)

        for dependency in dependencies_map[task_id]:
            if has_cycle(dependency):
                return True

        active.remove(task_id)
        visited.add(task_id)

        return False

    for task_id in task_ids:
        if has_cycle(task_id):
            raise ValueError("TaskPlan contains circular dependencies.")


def create_execution_plan(
    llm,
    request: BusinessRequest,
    available_agents: set[str] | None = None,
):

    active_registry = _get_active_registry(available_agents)

    available_capabilities = {
        agent: info["capabilities"]
        for agent, info in active_registry.items()
    }

    complexity_level = getattr(request, "complexity_level", "medium")
    complexity_score = getattr(request, "complexity_score", 3)
    if complexity_level == "low":
        complexity_guidance = (
            "Keep the plan minimal: prefer 1 focused task unless a second "
            "distinct capability is explicitly required by the objective."
        )
    elif complexity_level == "high":
        complexity_guidance = (
            "Model cross-department DAG dependencies carefully and cover all "
            "requested departments needed for downstream prediction or optimization."
        )
    else:
        complexity_guidance = (
            "Create only the necessary per-department tasks and consolidate "
            "overlapping analyses at the same dependency level."
        )

    prompt = f"""
You are a Business Task Planning component
inside an AI-powered Business Decision System.

Query Complexity: {complexity_level.upper()} (score={complexity_score}/10)
Adaptive Planning Guidance: {complexity_guidance}

Business Request:
{request.model_dump_json(indent=2)}

Available Department Agents and Capabilities:
{available_capabilities}

Instructions:

1. Break the business objective into executable
   department-level tasks.

2. Assign the most suitable required_capability
   to each task.

3. Choose capabilities ONLY from the provided list.

4. Do not invent new capabilities.

5. Set assigned_agent to null.
   The Router will assign the appropriate agent.

6. Define dependencies between tasks using task IDs.

7. Create a dependency only when a task genuinely
   requires the output of another task to execute.

8. Tasks that can execute independently must have
   an empty dependencies list.

9. Every dependency must reference an existing task_id
   in the generated TaskPlan.

10. Never create self-dependencies or circular dependencies.

11. Use unique task_id values for all tasks.

12. Do not create artificial dependencies just to
    execute tasks sequentially.

13. Set every task status to pending.

14. Create tasks ONLY for department agents
    available in the provided registry.

15. NEVER create tasks for Prediction or Optimization.
    They are separate downstream components and
    are handled by the Post Execution Processor.

16. Create only tasks necessary to fulfill
    the user's business objective.

17. Do not create unnecessary or duplicate tasks.

18. If none of the requested departments are currently
    available in the provided registry, return an empty
    tasks list ([]).

19. Consolidate overlapping analyses for the SAME department
    when they sit at the SAME dependency level (for example,
    do not split a general profitability request into separate
    revenue_analysis, cost_analysis, and profit_margin_calculation
    tasks when one capability covers the request). However,
    keep separate tasks for the same department whenever a
    cross-department dependency sits between them (e.g.,
    Finance T1 -> Marketing T2 -> Finance T3) or when genuinely
    distinct, non-overlapping capabilities are required.

Return a structured TaskPlan.
"""

    result = invoke_structured_llm(llm, TaskPlan, prompt)

    _validate_execution_plan(
        result.tasks,
        available_agents=available_agents,
    )

    return result.tasks
