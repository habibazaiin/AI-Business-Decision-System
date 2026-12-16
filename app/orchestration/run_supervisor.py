
import uuid

from app.contracts.workflow_state import BusinessState

from app.orchestration.request_understanding import understand_request
from app.orchestration.task_planner import create_execution_plan
from app.orchestration.router import route_tasks
from app.orchestration.execution_coordinator import execute_tasks


def run_supervisor(
    llm,
    user_query: str,
    max_workers: int = 4
) -> BusinessState:

    # 1. Initialize the shared workflow state
    state: BusinessState = {
        "user_query": user_query,
        "memory_context": {},
        "agent_results": {},
        "errors": []
    }

    request_id = str(uuid.uuid4())

    # 2. Understand the user's request
    request = understand_request(
        llm=llm,
        user_query=user_query
    )

    state["request"] = request.model_dump()

    # 3. Create the execution plan
    tasks = create_execution_plan(
        llm=llm,
        request=request
    )

    state["execution_plan"] = [
        task.model_dump()
        for task in tasks
    ]

    # 4. Route tasks to suitable agents
    routed_tasks = route_tasks(tasks)

    state["selected_agents"] = list(dict.fromkeys(
        task.assigned_agent
        for task in routed_tasks
    ))

    # 5. Execute tasks
    results = execute_tasks(
        tasks=routed_tasks,
        request=request,
        request_id=request_id,
        max_workers=max_workers,
        state=state
    )

    # 6. Return the updated workflow state
    return state
