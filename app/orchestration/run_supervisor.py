from typing import Any, Callable, Iterator

from app.contracts.workflow_state import BusinessState
from app.orchestration.agent_executor_registry import get_implemented_agents
from app.orchestration.execution_coordinator import execute_tasks
from app.orchestration.post_execution_processor import (
    process_post_execution,
)
from app.orchestration.request_understanding import understand_request
from app.orchestration.response_aggregator import (
    aggregate_final_response,
)
from app.orchestration.router import route_tasks
from app.orchestration.supervisor_graph import (
    build_initial_state,
    build_supervisor_graph,
    get_supervisor_mermaid,
)
from app.orchestration.task_planner import create_execution_plan


def _prepare_graph_and_config(
    llm,
    user_query: str,
    max_workers: int = 4,
    prediction_component: Callable | None = None,
    optimization_engine: Callable | None = None,
    memory_resolver: Any | None = None,
    memory_manager: Any | None = None,
    checkpointer: Any | None = None,
    thread_id: str | None = None,
    on_task_event: Callable[[dict[str, Any]], None] | None = None,
):
    initial_state = build_initial_state(user_query)

    graph = build_supervisor_graph(
        llm=llm,
        max_workers=max_workers,
        prediction_component=prediction_component,
        optimization_engine=optimization_engine,
        memory_resolver=memory_resolver,
        memory_manager=memory_manager,
        checkpointer=checkpointer,
        implemented_agents=get_implemented_agents(),
        on_task_event=on_task_event,
        understand_fn=understand_request,
        plan_fn=create_execution_plan,
        route_fn=route_tasks,
        execute_fn=execute_tasks,
        post_execution_fn=process_post_execution,
        aggregate_fn=aggregate_final_response,
    )

    config = (
        {"configurable": {"thread_id": thread_id or initial_state["request_id"]}}
        if checkpointer is not None
        else None
    )

    return graph, initial_state, config


def run_supervisor(
    llm,
    user_query: str,
    max_workers: int = 4,
    prediction_component: Callable | None = None,
    optimization_engine: Callable | None = None,
    memory_resolver: Any | None = None,
    memory_manager: Any | None = None,
    checkpointer: Any | None = None,
    thread_id: str | None = None,
    on_task_event: Callable[[dict[str, Any]], None] | None = None,
) -> BusinessState:
    """Execute the full Supervisor workflow via LangGraph and return final state."""
    graph, initial_state, config = _prepare_graph_and_config(
        llm=llm,
        user_query=user_query,
        max_workers=max_workers,
        prediction_component=prediction_component,
        optimization_engine=optimization_engine,
        memory_resolver=memory_resolver,
        memory_manager=memory_manager,
        checkpointer=checkpointer,
        thread_id=thread_id,
        on_task_event=on_task_event,
    )

    if config is not None:
        return graph.invoke(initial_state, config=config)

    return graph.invoke(initial_state)


def stream_supervisor(
    llm,
    user_query: str,
    max_workers: int = 4,
    prediction_component: Callable | None = None,
    optimization_engine: Callable | None = None,
    memory_resolver: Any | None = None,
    memory_manager: Any | None = None,
    checkpointer: Any | None = None,
    thread_id: str | None = None,
    on_task_event: Callable[[dict[str, Any]], None] | None = None,
) -> Iterator[tuple[str, dict[str, Any], BusinessState]]:
    """
    Stream each completed LangGraph node update.

    Yields tuples of (node_name, node_update, merged_state).
    """
    graph, initial_state, config = _prepare_graph_and_config(
        llm=llm,
        user_query=user_query,
        max_workers=max_workers,
        prediction_component=prediction_component,
        optimization_engine=optimization_engine,
        memory_resolver=memory_resolver,
        memory_manager=memory_manager,
        checkpointer=checkpointer,
        thread_id=thread_id,
        on_task_event=on_task_event,
    )

    current_state: BusinessState = dict(initial_state)

    stream_kwargs: dict[str, Any] = {"stream_mode": "updates"}
    if config is not None:
        stream_kwargs["config"] = config

    for event in graph.stream(initial_state, **stream_kwargs):
        for node_name, node_update in event.items():
            update_dict = node_update if isinstance(node_update, dict) else {}
            current_state = {**current_state, **update_dict}
            yield node_name, update_dict, current_state


__all__ = [
    "run_supervisor",
    "stream_supervisor",
    "get_supervisor_mermaid",
]
