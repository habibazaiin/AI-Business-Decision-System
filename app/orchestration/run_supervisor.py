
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

    request = understand_request(
        llm=llm,
        user_query=user_query
    )

    state["request"] = request.model_dump()

    # ----------------------------------
    # 3. Create execution plan
    # ----------------------------------

    tasks = create_execution_plan(
        llm=llm,
        request=request
    )

    state["execution_plan"] = [
        task.model_dump()
        for task in tasks
    ]

    # ----------------------------------
    # 4. Route tasks to agents
    # ----------------------------------

    routed_tasks = route_tasks(tasks)

    state["selected_agents"] = list(dict.fromkeys(
        task.assigned_agent
        for task in routed_tasks
    ))

    # ----------------------------------
    # 5. Execute department agents
    # ----------------------------------

    execute_tasks(
        tasks=routed_tasks,
        request=request,
        request_id=request_id,
        max_workers=max_workers,
        state=state
    )

    # ----------------------------------
    # 6. Process Prediction and Optimization
    # ----------------------------------

    process_post_execution(
        state=state,
        request=request,
        prediction_component=prediction_component,
        optimization_engine=optimization_engine,
    )

    # ----------------------------------
    # 7. Return final workflow state
    # ----------------------------------

    return state
