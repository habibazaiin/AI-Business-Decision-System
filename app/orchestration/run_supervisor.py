
import uuid
from typing import Callable

from app.contracts.workflow_state import BusinessState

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


def _add_error(state: BusinessState, stage: str, error: Exception):
    """
    Safely record an unexpected workflow-level error.
    """

    state.setdefault("errors", [])

    state["errors"].append(
        f"{stage} error: {str(error)}"
    )


def run_supervisor(
    llm,
    user_query: str,
    max_workers: int = 4,
    prediction_component: Callable | None = None,
    optimization_engine: Callable | None = None,
) -> BusinessState:

    # ----------------------------------
    # 1. Initialize workflow state
    # ----------------------------------

    request_id = str(uuid.uuid4())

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
    # 2. Understand user request
    # ----------------------------------

    try:
        request = understand_request(
            llm=llm,
            user_query=user_query
        )

        state["request"] = request.model_dump()

    except Exception as error:
        _add_error(
            state,
            "Request understanding",
            error
        )
        return state

    # ----------------------------------
    # 3. Create execution plan
    # ----------------------------------

    try:
        tasks = create_execution_plan(
            llm=llm,
            request=request
        )

        state["execution_plan"] = [
            task.model_dump()
            for task in tasks
        ]

    except Exception as error:
        _add_error(
            state,
            "Task planning",
            error
        )
        return state

    # ----------------------------------
    # 4. Route tasks to agents
    # ----------------------------------

    try:
        routed_tasks = route_tasks(tasks)

        state["selected_agents"] = list(dict.fromkeys(
            task.assigned_agent
            for task in routed_tasks
            if task.assigned_agent is not None
        ))

    except Exception as error:
        _add_error(
            state,
            "Task routing",
            error
        )
        return state

    # ----------------------------------
    # 5. Execute department agents
    # ----------------------------------

    try:
        execute_tasks(
            tasks=routed_tasks,
            request=request,
            request_id=request_id,
            max_workers=max_workers,
            state=state
        )

    except Exception as error:
        _add_error(
            state,
            "Agent execution",
            error
        )

        # Continue to post-execution processing.
        # Any results already stored in state are preserved.

    # ----------------------------------
    # 6. Process Prediction and Optimization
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
            error
        )

    # ----------------------------------
    # 7. Aggregate final response
    # ----------------------------------

    try:
        final_response = aggregate_final_response(state)

        state["final_response_data"] = (
            final_response.model_dump(mode="json")
        )

        state["final_response"] = final_response.overview

    except Exception as error:
        _add_error(
            state,
            "Final response aggregation",
            error
        )

    # ----------------------------------
    # 8. Return final workflow state
    # ----------------------------------

    return state
