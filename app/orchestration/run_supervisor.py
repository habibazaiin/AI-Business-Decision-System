import logging
import uuid
from typing import Any, Callable

from app.contracts.workflow_state import BusinessState

from app.orchestration.agent_executor_registry import get_implemented_agents
from app.orchestration.request_understanding import understand_request
from app.orchestration.task_planner import create_execution_plan
from app.orchestration.router import route_tasks
from app.orchestration.execution_coordinator import execute_tasks
from app.orchestration.post_execution_processor import (
    process_post_execution,
)
from app.orchestration.response_aggregator import (
    aggregate_final_response,
)

logger = logging.getLogger(__name__)

DEPARTMENT_TO_AGENT = {
    "Sales": "SalesAgent",
    "SalesAgent": "SalesAgent",
    "Marketing": "MarketingAgent",
    "MarketingAgent": "MarketingAgent",
    "Finance": "FinanceAgent",
    "FinanceAgent": "FinanceAgent",
    "Inventory": "InventoryAgent",
    "InventoryAgent": "InventoryAgent",
}


def _add_error(state: BusinessState, stage: str, error: Exception):
    """
    Safely record an unexpected workflow-level error.
    """

    state.setdefault("errors", [])

    state["errors"].append(
        f"{stage} error: {str(error)}"
    )


def _record_unimplemented_agents(
    state: BusinessState,
    request,
    implemented_agents: set[str],
):
    """
    Track any requested departments whose agents are not yet implemented.
    """

    departments = getattr(request, "departments", []) or []
    pending = state.setdefault("pending_components", [])

    for department in departments:
        agent_name = DEPARTMENT_TO_AGENT.get(department, department)
        if agent_name not in implemented_agents and agent_name not in pending:
            pending.append(agent_name)


def _finalize_state(state: BusinessState) -> None:
    """Populate final_response_data and final_response on the workflow state."""

    try:
        final_response = aggregate_final_response(state)

        state["final_response_data"] = (
            final_response.model_dump(mode="json")
        )

        state["final_response"] = (
            final_response.executive_summary or final_response.overview
        )

        logger.info(
            "Supervisor completed | request_id=%s | status=%s",
            state.get("request_id"),
            final_response.workflow_status,
        )

    except Exception as error:
        _add_error(
            state,
            "Final response aggregation",
            error,
        )


def run_supervisor(
    llm,
    user_query: str,
    max_workers: int = 4,
    prediction_component: Callable | None = None,
    optimization_engine: Callable | None = None,
    memory_resolver: Any | None = None,
    memory_manager: Any | None = None,
) -> BusinessState:

    # ----------------------------------
    # 1. Initialize workflow state
    # ----------------------------------

    request_id = str(uuid.uuid4())
    implemented_agents = get_implemented_agents()

    logger.info(
        "Supervisor started | request_id=%s | implemented_agents=%s",
        request_id,
        sorted(implemented_agents),
    )

    state: BusinessState = {
        "user_query": user_query,
        "request_id": request_id,
        "memory_context": {},
        "agent_results": {},
        "prediction_results": {},
        "optimization_results": {},
        "scenarios": [],
        "pending_components": [],
        "errors": [],
    }

    # ----------------------------------
    # 2. Resolve historical memory context
    # ----------------------------------

    if memory_resolver is not None:
        try:
            resolved_memory = memory_resolver.resolve(user_query)
            state["memory_context"] = (
                resolved_memory.model_dump(mode="json")
                if hasattr(resolved_memory, "model_dump")
                else dict(resolved_memory)
            )
            logger.info(
                "Memory resolved | request_id=%s | status=%s",
                request_id,
                state["memory_context"].get("resolution_status"),
            )
        except Exception as error:
            _add_error(
                state,
                "Memory resolution",
                error,
            )

    # ----------------------------------
    # 3. Understand user request
    # ----------------------------------

    try:
        memory_context = state.get("memory_context", {})
        if (
            isinstance(memory_context, dict)
            and memory_context.get("resolution_status") == "resolved"
        ):
            request = understand_request(
                llm=llm,
                user_query=user_query,
                memory_context=memory_context,
            )
        else:
            request = understand_request(
                llm=llm,
                user_query=user_query,
            )

        state["request"] = request.model_dump()
        _record_unimplemented_agents(
            state=state,
            request=request,
            implemented_agents=implemented_agents,
        )

    except Exception as error:
        _add_error(
            state,
            "Request understanding",
            error,
        )
        _finalize_state(state)
        return state

    # ----------------------------------
    # 4. Create execution plan
    # ----------------------------------

    try:
        tasks = create_execution_plan(
            llm=llm,
            request=request,
            available_agents=implemented_agents,
        )

        state["execution_plan"] = [
            task.model_dump()
            for task in tasks
        ]

        logger.info(
            "Task plan created | request_id=%s | tasks=%d",
            request_id,
            len(tasks),
        )

    except Exception as error:
        _add_error(
            state,
            "Task planning",
            error,
        )
        _finalize_state(state)
        return state

    # ----------------------------------
    # 5. Route tasks to agents
    # ----------------------------------

    try:
        routed_tasks = route_tasks(tasks)

        state["execution_plan"] = [
            task.model_dump()
            for task in routed_tasks
        ]

        state["selected_agents"] = list(dict.fromkeys(
            task.assigned_agent
            for task in routed_tasks
            if task.assigned_agent is not None
        ))

        logger.info(
            "Tasks routed | request_id=%s | selected_agents=%s",
            request_id,
            state["selected_agents"],
        )

    except Exception as error:
        _add_error(
            state,
            "Task routing",
            error,
        )
        _finalize_state(state)
        return state

    # ----------------------------------
    # 6. Execute department agents
    # ----------------------------------

    try:
        execute_tasks(
            tasks=routed_tasks,
            request=request,
            request_id=request_id,
            max_workers=max_workers,
            state=state,
        )

    except Exception as error:
        _add_error(
            state,
            "Agent execution",
            error,
        )

        # Continue to post-execution processing.
        # Any results already stored in state are preserved.

    # ----------------------------------
    # 7. Process Prediction and Optimization
    # ----------------------------------

    try:
        process_post_execution(
            state=state,
            request=request,
            prediction_component=prediction_component,
            optimization_engine=optimization_engine,
        )

    except Exception as error:
        _add_error(
            state,
            "Post-execution processing",
            error,
        )

    # ----------------------------------
    # 8. Aggregate final response
    # ----------------------------------

    _finalize_state(state)

    # ----------------------------------
    # 9. Save workflow memory
    # ----------------------------------

    if memory_manager is not None:
        try:
            saved_ids = memory_manager.save_workflow_memory(state)
            state.setdefault("memory_context", {})[
                "saved_memory_ids"
            ] = saved_ids
        except Exception as error:
            _add_error(
                state,
                "Memory saving",
                error,
            )

    # ----------------------------------
    # 10. Return final workflow state
    # ----------------------------------

    return state
