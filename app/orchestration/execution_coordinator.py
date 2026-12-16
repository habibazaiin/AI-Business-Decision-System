
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Any

from app.contracts.supervisor_schemas import BusinessRequest, Task
from app.contracts.workflow_state import BusinessState

from app.orchestration.input_builder import build_agent_input
from app.orchestration.agent_executor_registry import get_agent_executor


def _update_task_state(
    task: Task,
    state: Optional[BusinessState]
):
    """
    Update the task status and assigned agent
    inside the shared BusinessState.
    """

    if state is None:
        return

    for task_data in state.get("execution_plan", []):
        if task_data["task_id"] == task.task_id:
            task_data["status"] = task.status
            task_data["assigned_agent"] = task.assigned_agent
            break


def execute_task(
    task: Task,
    request: BusinessRequest,
    request_id: str,
    context: Optional[dict[str, Any]] = None,
    data_references: Optional[list[str]] = None
):
    # 1. Get the assigned agent executor
    agent_executor = get_agent_executor(task.assigned_agent)

    # 2. Build the agent input
    agent_input = build_agent_input(
        task=task,
        request=request,
        request_id=request_id,
        context=context,
        data_references=data_references
    )

    # 3. Execute the agent
    result = agent_executor(agent_input)

    return result


def execute_tasks(
    tasks: list[Task],
    request: BusinessRequest,
    request_id: str,
    max_workers: int = 4,
    state: Optional[BusinessState] = None
):

    # Tasks waiting for execution
    pending = {
        task.task_id: task
        for task in tasks
    }

    # Successfully completed task results
    completed = {}

    # Validate duplicate task IDs
    if len(pending) != len(tasks):
        raise ValueError("Duplicate task IDs found.")

    # Validate dependencies
    task_ids = set(pending.keys())

    for task in tasks:
        for dependency in task.dependencies:
            if dependency not in task_ids:
                raise ValueError(
                    f"Task {task.task_id} depends on "
                    f"unknown task {dependency}"
                )

    # Execute tasks
    with ThreadPoolExecutor(max_workers=max_workers) as executor:

        while pending:

            # Find tasks whose dependencies are completed
            ready_tasks = [
                task
                for task in pending.values()
                if all(
                    dependency in completed
                    for dependency in task.dependencies
                )
            ]

            # Detect dependency cycles or blocked tasks
            if not ready_tasks:
                error_message = (
                    "No tasks are ready. "
                    "Check task dependencies for cycles."
                )

                if state is not None:
                    state.setdefault("errors", []).append(error_message)

                raise ValueError(error_message)

            # Prepare and submit ready tasks
            futures = {}

            for task in ready_tasks:

                # Pass the actual results of this task's dependencies
                dependency_results = {
                    dependency: completed[dependency]
                    for dependency in task.dependencies
                }

                future = executor.submit(
                    execute_task,
                    task,
                    request,
                    request_id,
                    dependency_results
                )

                futures[future] = task

            # Collect results from the current execution batch
            batch_errors = []

            for future in as_completed(futures):

                task = futures[future]

                try:
                    result = future.result()

                    if result.status != "completed":
                        raise RuntimeError(
                            f"Task {task.task_id} returned "
                            f"status: {result.status}"
                        )

                    # Update task status
                    task.status = "completed"

                    # Save the result
                    completed[task.task_id] = result
                    del pending[task.task_id]

                    # Save result immediately in shared state
                    if state is not None:
                        state.setdefault(
                            "agent_results", {}
                        )[task.task_id] = result

                    # Update execution plan status
                    _update_task_state(task, state)

                except Exception as error:

                    task.status = "failed"
                    _update_task_state(task, state)

                    error_message = (
                        f"Execution failed for task "
                        f"{task.task_id}: {error}"
                    )

                    batch_errors.append(error_message)

                    if state is not None:
                        state.setdefault(
                            "errors", []
                        ).append(error_message)

            # Stop execution if any task in this batch failed
            if batch_errors:
                raise RuntimeError(
                    "\n".join(batch_errors)
                )

    return completed
