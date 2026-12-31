
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional, Any

from app.contracts.supervisor_schemas import BusinessRequest, Task
from app.contracts.workflow_state import BusinessState
from app.contracts.agent_output import AgentOutput

from app.orchestration.input_builder import build_agent_input
from app.orchestration.agent_executor_registry import get_agent_executor
from app.orchestration.request_understanding import _compact_memory_context
from app.orchestration.workflow_logger import extract_agent_trace_details
from app.shared.logging import get_agent_logger

_ORCHESTRATION_AGENT_NAMESPACE = "app.orchestration.agents"


def _emit_task_event(
    callback: Callable[[dict[str, Any]], None] | None,
    payload: dict[str, Any],
) -> None:
    if callback is None:
        return
    try:
        callback(payload)
    except Exception:
        pass


def _compact_memory_for_agent(memory_context: dict) -> dict:
    return {
        "resolution_status": memory_context.get("resolution_status"),
        "selected_request_id": memory_context.get("selected_request_id"),
        "resolution_reason": memory_context.get("resolution_reason", ""),
        "total_memories": memory_context.get("total_memories", 0),
        "memories": _compact_memory_context(
            memory_context,
            max_memories=6,
            max_chars=400,
        ),
    }


def _update_task_state(
    task: Task,
    state: Optional[BusinessState]
):
    """Update task status inside the shared BusinessState."""

    if state is None:
        return

    for task_data in state.get("execution_plan", []):
        if task_data["task_id"] == task.task_id:
            task_data["status"] = task.status
            task_data["assigned_agent"] = task.assigned_agent
            break


def _add_error(
    state: Optional[BusinessState],
    message: str
):
    """Add an error message to the workflow state."""

    if state is not None:
        state.setdefault("errors", []).append(message)


def _mark_blocked_tasks(
    pending: dict[str, Task],
    failed: set[str],
    blocked: set[str],
    state: Optional[BusinessState],
    on_task_event: Callable[[dict[str, Any]], None] | None = None,
):
    """
    Mark tasks as blocked when one or more dependencies
    have failed or are already blocked.

    Returns True if at least one task was marked as blocked.
    """

    newly_blocked = []

    for task_id, task in pending.items():

        unavailable_dependencies = [
            dependency
            for dependency in task.dependencies
            if dependency in failed or dependency in blocked
        ]

        if unavailable_dependencies:
            newly_blocked.append(
                (task_id, task, unavailable_dependencies)
            )

    for task_id, task, dependencies in newly_blocked:

        task.status = "blocked"
        blocked.add(task_id)

        _update_task_state(task, state)
        get_agent_logger(
            task.assigned_agent or "UnknownAgent",
            logger_namespace=_ORCHESTRATION_AGENT_NAMESPACE,
        ).blocked(
            dependencies,
            request_id=(state or {}).get("request_id", ""),
            task_id=task_id,
        )
        _emit_task_event(
            on_task_event,
            {
                "event": "task_blocked",
                "task_id": task_id,
                "agent_name": task.assigned_agent,
                "dependencies": dependencies,
            },
        )

        _add_error(
            state,
            (
                f"Task {task_id} was blocked because "
                f"dependencies were unavailable: {dependencies}"
            )
        )

        del pending[task_id]

    return bool(newly_blocked)


def execute_task(
    task: Task,
    request: BusinessRequest,
    request_id: str,
    context: Optional[dict[str, Any]] = None,
    data_references: Optional[list[str]] = None
) -> AgentOutput:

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
    raw_result = agent_executor(agent_input)

    # 4. Validate AgentOutput schema
    result = (
        raw_result
        if isinstance(raw_result, AgentOutput)
        else AgentOutput.model_validate(raw_result)
    )

    # 5. Validate output identity
    if result.request_id != request_id:
        raise ValueError("Agent request_id mismatch.")

    if result.task_id != task.task_id:
        raise ValueError("Agent task_id mismatch.")

    if result.agent_name != task.assigned_agent:
        raise ValueError("Agent name mismatch.")

    # 6. Reject failed Agent outputs
    if result.status == "failed":
        raise RuntimeError(
            f"Agent returned failed status: {result.errors}"
        )

    return result


def execute_tasks(
    tasks: list[Task],
    request: BusinessRequest,
    request_id: str,
    max_workers: int = 4,
    state: Optional[BusinessState] = None,
    on_task_event: Callable[[dict[str, Any]], None] | None = None,
):

    if max_workers < 1:
        raise ValueError("max_workers must be at least 1.")

    # Tasks waiting for execution
    pending = {
        task.task_id: task
        for task in tasks
    }

    # Successfully completed or partially completed results
    available_results = {}

    # Failed and blocked task IDs
    failed = set()
    blocked = set()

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

            if dependency == task.task_id:
                raise ValueError(
                    f"Task {task.task_id} cannot depend on itself."
                )

    # Execute tasks
    with ThreadPoolExecutor(max_workers=max_workers) as executor:

        while pending:

            # 1. Propagate blocked status until no more tasks can be blocked
            while _mark_blocked_tasks(
                pending=pending,
                failed=failed,
                blocked=blocked,
                state=state,
                on_task_event=on_task_event,
            ):
                pass

            if not pending:
                break

            # 2. Find tasks whose dependencies are available
            ready_tasks = [
                task
                for task in pending.values()
                if all(
                    dependency in available_results
                    for dependency in task.dependencies
                )
            ]

            # 3. Detect dependency cycles or unresolved tasks
            if not ready_tasks:

                error_message = (
                    "No tasks are ready. "
                    "Check task dependencies for cycles."
                )

                _add_error(state, error_message)

                raise ValueError(error_message)

            # 4. Submit ready tasks in parallel
            futures = {}
            task_start_times: dict[str, float] = {}

            for task in ready_tasks:

                dependency_results = {
                    dependency: (
                        available_results[dependency].model_dump(mode="json")
                        if hasattr(available_results[dependency], "model_dump")
                        else available_results[dependency]
                    )
                    for dependency in task.dependencies
                }

                if (
                    state is not None
                    and isinstance(state.get("memory_context"), dict)
                    and state["memory_context"].get("resolution_status") == "resolved"
                ):
                    dependency_results["memory_context"] = (
                        _compact_memory_for_agent(state["memory_context"])
                    )

                task.status = "running"
                task_start_times[task.task_id] = time.perf_counter()
                _update_task_state(task, state)
                get_agent_logger(
                    task.assigned_agent or "UnknownAgent",
                    logger_namespace=_ORCHESTRATION_AGENT_NAMESPACE,
                ).start(
                    request_id=request_id,
                    task_id=task.task_id,
                    task_type=task.required_capability,
                    message=task.description,
                )
                _emit_task_event(
                    on_task_event,
                    {
                        "event": "task_started",
                        "task_id": task.task_id,
                        "agent_name": task.assigned_agent,
                        "capability": task.required_capability,
                        "dependencies": task.dependencies,
                        "description": task.description,
                    },
                )

                future = executor.submit(
                    execute_task,
                    task,
                    request,
                    request_id,
                    dependency_results
                )

                futures[future] = task

            # 5. Collect results
            for future in as_completed(futures):

                task = futures[future]
                started_at = task_start_times.get(task.task_id)
                duration_s = (
                    round(time.perf_counter() - started_at, 2)
                    if started_at is not None
                    else 0.0
                )

                try:
                    result = future.result()

                    # Preserve completed and partial results
                    task.status = result.status

                    available_results[task.task_id] = result

                    del pending[task.task_id]

                    # Save result in shared workflow state
                    if state is not None:
                        state.setdefault(
                            "agent_results", {}
                        )[task.task_id] = result

                    trace_details = extract_agent_trace_details(
                        agent_name=task.assigned_agent or result.agent_name,
                        task_type=task.required_capability,
                        result=result,
                    )

                    _update_task_state(task, state)
                    agent_log = get_agent_logger(
                        task.assigned_agent or result.agent_name,
                        logger_namespace=_ORCHESTRATION_AGENT_NAMESPACE,
                    )
                    if trace_details["tools_used"]:
                        agent_log.stage(
                            "tools",
                            f"used {trace_details['tools_used']}",
                            request_id=request_id,
                            task_id=task.task_id,
                        )
                    agent_log.completed(
                        request_id=request_id,
                        task_id=task.task_id,
                        status=result.status,
                        duration_s=duration_s,
                        tools_used=trace_details["tools_used"],
                    )
                    _emit_task_event(
                        on_task_event,
                        {
                            "event": "task_completed",
                            "task_id": task.task_id,
                            "agent_name": task.assigned_agent,
                            "status": result.status,
                            "summary": result.summary,
                            "duration_s": duration_s,
                            "tools_used": trace_details["tools_used"],
                        },
                    )

                except Exception as error:

                    task.status = "failed"
                    failed.add(task.task_id)

                    del pending[task.task_id]

                    _update_task_state(task, state)
                    get_agent_logger(
                        task.assigned_agent or "UnknownAgent",
                        logger_namespace=_ORCHESTRATION_AGENT_NAMESPACE,
                    ).failed(
                        error,
                        request_id=request_id,
                        task_id=task.task_id,
                        duration_s=duration_s,
                    )
                    _emit_task_event(
                        on_task_event,
                        {
                            "event": "task_failed",
                            "task_id": task.task_id,
                            "agent_name": task.assigned_agent,
                            "error": str(error),
                            "duration_s": duration_s,
                        },
                    )

                    error_message = (
                        f"Execution failed for task "
                        f"{task.task_id}: {error}"
                    )

                    _add_error(state, error_message)

            # The loop continues:
            # independent tasks can still run,
            # while dependent tasks will be marked blocked.

    return available_results
