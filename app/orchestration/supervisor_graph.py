import logging
import uuid
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from app.contracts.supervisor_schemas import BusinessRequest, Task
from app.contracts.workflow_state import BusinessState
from app.orchestration.agent_executor_registry import get_implemented_agents
from app.orchestration.execution_coordinator import execute_tasks
from app.orchestration.post_execution_processor import process_post_execution
from app.orchestration.request_understanding import understand_request
from app.orchestration.response_aggregator import aggregate_final_response
from app.orchestration.router import route_tasks
from app.orchestration.task_planner import create_execution_plan

logger = logging.getLogger(__name__)

NON_ANALYSIS_INTENTS = {
    "greeting_or_help",
    "needs_clarification",
    "out_of_scope",
    "security_blocked",
    "unsupported_action",
}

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


def build_initial_state(
    user_query: str,
    request_id: str | None = None,
) -> BusinessState:
    """Create a fresh BusinessState for a supervisor workflow run."""
    return {
        "user_query": user_query,
        "request_id": request_id or str(uuid.uuid4()),
        "memory_context": {},
        "agent_results": {},
        "prediction_results": {},
        "optimization_results": {},
        "scenarios": [],
        "pending_components": [],
        "errors": [],
    }


def _append_error(
    state: BusinessState,
    stage: str,
    error: Exception,
) -> list[str]:
    """Return a new errors list containing the formatted stage error."""
    return [*state.get("errors", []), f"{stage} error: {str(error)}"]


def _collect_unimplemented_agents(
    state: BusinessState,
    request: Any,
    implemented_agents: set[str],
) -> list[str]:
    """Return an updated pending_components list for unimplemented departments."""
    pending = list(state.get("pending_components", []))
    departments = getattr(request, "departments", []) or []

    for department in departments:
        agent_name = DEPARTMENT_TO_AGENT.get(department, department)
        if agent_name not in implemented_agents and agent_name not in pending:
            pending.append(agent_name)

    return pending


def build_supervisor_graph(
    llm=None,
    max_workers: int = 4,
    prediction_component: Callable | None = None,
    optimization_engine: Callable | None = None,
    memory_resolver: Any | None = None,
    memory_manager: Any | None = None,
    checkpointer: Any | None = None,
    implemented_agents: set[str] | None = None,
    on_task_event: Callable[[dict[str, Any]], None] | None = None,
    understand_fn: Callable = understand_request,
    plan_fn: Callable = create_execution_plan,
    route_fn: Callable = route_tasks,
    execute_fn: Callable = execute_tasks,
    post_execution_fn: Callable = process_post_execution,
    aggregate_fn: Callable = aggregate_final_response,
):
    """
    Build and compile the Supervisor orchestration workflow as a LangGraph StateGraph.
    """
    active_agents = (
        set(implemented_agents)
        if implemented_agents is not None
        else get_implemented_agents()
    )

    # Per-request_id runtime cache for passing live objects (and halt flags)
    # between nodes without breaking mock objects or leaking state across runs.
    runtime: dict[str, dict[str, Any]] = {}

    def _get_ctx(state: BusinessState) -> dict[str, Any]:
        req_id = state.get("request_id") or str(uuid.uuid4())
        return runtime.setdefault(req_id, {"halted": False})

    # ----------------------------------
    # Node 1: Resolve Memory
    # ----------------------------------
    def resolve_memory_node(state: BusinessState) -> dict[str, Any]:
        req_id = state.get("request_id") or str(uuid.uuid4())
        runtime[req_id] = {"halted": False}

        logger.info(
            "Supervisor started | request_id=%s | implemented_agents=%s",
            req_id,
            sorted(active_agents),
        )

        if memory_resolver is None:
            return {"request_id": req_id}

        try:
            resolved_memory = memory_resolver.resolve(state["user_query"])
            memory_dict = (
                resolved_memory.model_dump(mode="json")
                if hasattr(resolved_memory, "model_dump")
                else dict(resolved_memory)
            )
            logger.info(
                "Memory resolved | request_id=%s | status=%s",
                req_id,
                memory_dict.get("resolution_status"),
            )
            return {
                "request_id": req_id,
                "memory_context": memory_dict,
            }
        except Exception as error:
            return {
                "request_id": req_id,
                "errors": _append_error(state, "Memory resolution", error),
            }

    # ----------------------------------
    # Node 2: Understand Request
    # ----------------------------------
    def understand_request_node(state: BusinessState) -> dict[str, Any]:
        ctx = _get_ctx(state)
        try:
            memory_context = state.get("memory_context", {})
            if (
                isinstance(memory_context, dict)
                and memory_context.get("resolution_status") == "resolved"
            ):
                request = understand_fn(
                    llm=llm,
                    user_query=state["user_query"],
                    memory_context=memory_context,
                )
            else:
                request = understand_fn(
                    llm=llm,
                    user_query=state["user_query"],
                )

            ctx["request"] = request

            intent_type = getattr(request, "intent_type", "business_analysis")
            if (
                intent_type == "business_analysis"
                and hasattr(request, "departments")
                and hasattr(request, "objective")
                and not (getattr(request, "departments", None) or [])
                and not getattr(request, "requires_prediction", False)
                and not getattr(request, "requires_optimization", False)
                and not (getattr(request, "objective", "") or "").strip()
            ):
                intent_type = "out_of_scope"
                if hasattr(request, "model_copy"):
                    request = request.model_copy(
                        update={"intent_type": "out_of_scope"}
                    )
                    ctx["request"] = request

            if intent_type in NON_ANALYSIS_INTENTS:
                ctx["halted"] = True
                logger.info(
                    "Supervisor short-circuited | request_id=%s | intent_type=%s",
                    state.get("request_id"),
                    intent_type,
                )
                return {
                    "request": request.model_dump(),
                    "pending_components": [],
                }

            pending = _collect_unimplemented_agents(
                state=state,
                request=request,
                implemented_agents=active_agents,
            )
            return {
                "request": request.model_dump(),
                "pending_components": pending,
            }
        except Exception as error:
            ctx["halted"] = True
            return {
                "errors": _append_error(state, "Request understanding", error),
            }

    # ----------------------------------
    # Node 3: Plan Tasks
    # ----------------------------------
    def plan_tasks_node(state: BusinessState) -> dict[str, Any]:
        ctx = _get_ctx(state)
        try:
            request = ctx.get("request")
            if request is None:
                request = BusinessRequest.model_validate(state["request"])
                ctx["request"] = request

            tasks = plan_fn(
                llm=llm,
                request=request,
                available_agents=active_agents,
            )
            ctx["tasks"] = tasks

            logger.info(
                "Task plan created | request_id=%s | tasks=%d",
                state.get("request_id"),
                len(tasks),
            )
            return {
                "execution_plan": [task.model_dump() for task in tasks],
            }
        except Exception as error:
            ctx["halted"] = True
            return {
                "errors": _append_error(state, "Task planning", error),
            }

    # ----------------------------------
    # Node 4: Route Tasks
    # ----------------------------------
    def route_tasks_node(state: BusinessState) -> dict[str, Any]:
        ctx = _get_ctx(state)
        try:
            tasks = ctx.get("tasks")
            if tasks is None:
                tasks = [
                    Task.model_validate(t)
                    for t in state.get("execution_plan", [])
                ]

            routed_tasks = route_fn(tasks)
            ctx["routed_tasks"] = routed_tasks

            selected_agents = list(dict.fromkeys(
                task.assigned_agent
                for task in routed_tasks
                if task.assigned_agent is not None
            ))
            logger.info(
                "Tasks routed | request_id=%s | selected_agents=%s",
                state.get("request_id"),
                selected_agents,
            )
            return {
                "execution_plan": [task.model_dump() for task in routed_tasks],
                "selected_agents": selected_agents,
            }
        except Exception as error:
            ctx["halted"] = True
            return {
                "errors": _append_error(state, "Task routing", error),
            }

    # ----------------------------------
    # Node 5: Execute Department Agents
    # ----------------------------------
    def execute_agents_node(state: BusinessState) -> dict[str, Any]:
        ctx = _get_ctx(state)
        request = ctx.get("request")
        if request is None:
            request = BusinessRequest.model_validate(state["request"])

        routed_tasks = ctx.get("routed_tasks")
        if routed_tasks is None:
            routed_tasks = [
                Task.model_validate(t)
                for t in state.get("execution_plan", [])
            ]

        working_state: BusinessState = {
            **state,
            "execution_plan": [
                dict(t) for t in state.get("execution_plan", [])
            ],
            "agent_results": dict(state.get("agent_results", {})),
            "pending_components": list(state.get("pending_components", [])),
            "errors": list(state.get("errors", [])),
        }

        try:
            execute_kwargs: dict[str, Any] = {
                "tasks": routed_tasks,
                "request": request,
                "request_id": state["request_id"],
                "max_workers": max_workers,
                "state": working_state,
            }
            if on_task_event is not None:
                execute_kwargs["on_task_event"] = on_task_event

            execute_fn(**execute_kwargs)
        except Exception as error:
            working_state["errors"].append(
                f"Agent execution error: {str(error)}"
            )

        return {
            "execution_plan": working_state["execution_plan"],
            "agent_results": working_state["agent_results"],
            "errors": working_state["errors"],
        }

    # ----------------------------------
    # Node 6: Post-Execution (Prediction & Optimization)
    # ----------------------------------
    def post_execution_node(state: BusinessState) -> dict[str, Any]:
        ctx = _get_ctx(state)
        request = ctx.get("request")
        if request is None:
            request = BusinessRequest.model_validate(state["request"])

        working_state: BusinessState = {
            **state,
            "prediction_results": dict(state.get("prediction_results", {})),
            "optimization_results": dict(state.get("optimization_results", {})),
            "scenarios": list(state.get("scenarios", [])),
            "pending_components": list(state.get("pending_components", [])),
            "errors": list(state.get("errors", [])),
        }

        try:
            post_execution_fn(
                state=working_state,
                request=request,
                prediction_component=prediction_component,
                optimization_engine=optimization_engine,
            )
        except Exception as error:
            working_state["errors"].append(
                f"Post-execution processing error: {str(error)}"
            )

        return {
            "prediction_results": working_state["prediction_results"],
            "optimization_results": working_state["optimization_results"],
            "scenarios": working_state["scenarios"],
            "pending_components": working_state["pending_components"],
            "errors": working_state["errors"],
        }

    # ----------------------------------
    # Node 7: Aggregate Final Response
    # ----------------------------------
    def aggregate_response_node(state: BusinessState) -> dict[str, Any]:
        try:
            final_response = aggregate_fn(state)
            logger.info(
                "Supervisor completed | request_id=%s | status=%s",
                state.get("request_id"),
                final_response.workflow_status,
            )
            return {
                "final_response_data": final_response.model_dump(mode="json"),
                "final_response": (
                    final_response.executive_summary or final_response.overview
                ),
            }
        except Exception as error:
            return {
                "errors": _append_error(
                    state,
                    "Final response aggregation",
                    error,
                ),
            }

    # ----------------------------------
    # Node 8: Save Memory
    # ----------------------------------
    def save_memory_node(state: BusinessState) -> dict[str, Any]:
        req_id = state.get("request_id", "")
        ctx = runtime.get(req_id, {})
        try:
            if memory_manager is None or ctx.get("halted", False):
                return {}

            saved_ids = memory_manager.save_workflow_memory(dict(state))
            updated_memory = dict(state.get("memory_context", {}))
            updated_memory["saved_memory_ids"] = saved_ids
            return {"memory_context": updated_memory}
        except Exception as error:
            return {
                "errors": _append_error(state, "Memory saving", error),
            }
        finally:
            runtime.pop(req_id, None)

    # ----------------------------------
    # Conditional Edge Router
    # ----------------------------------
    def _route_after_stage(next_node: str):
        def _router(state: BusinessState) -> str:
            req_id = state.get("request_id", "")
            if runtime.get(req_id, {}).get("halted", False):
                return "aggregate_response"
            return next_node

        return _router

    # ----------------------------------
    # Build LangGraph StateGraph
    # ----------------------------------
    builder = StateGraph(BusinessState)

    builder.add_node("resolve_memory", resolve_memory_node)
    builder.add_node("understand_request", understand_request_node)
    builder.add_node("plan_tasks", plan_tasks_node)
    builder.add_node("route_tasks", route_tasks_node)
    builder.add_node("execute_agents", execute_agents_node)
    builder.add_node("post_execution", post_execution_node)
    builder.add_node("aggregate_response", aggregate_response_node)
    builder.add_node("save_memory", save_memory_node)

    builder.add_edge(START, "resolve_memory")
    builder.add_edge("resolve_memory", "understand_request")

    builder.add_conditional_edges(
        "understand_request",
        _route_after_stage("plan_tasks"),
        {
            "plan_tasks": "plan_tasks",
            "aggregate_response": "aggregate_response",
        },
    )
    builder.add_conditional_edges(
        "plan_tasks",
        _route_after_stage("route_tasks"),
        {
            "route_tasks": "route_tasks",
            "aggregate_response": "aggregate_response",
        },
    )
    builder.add_conditional_edges(
        "route_tasks",
        _route_after_stage("execute_agents"),
        {
            "execute_agents": "execute_agents",
            "aggregate_response": "aggregate_response",
        },
    )

    def _route_after_aggregate(state: BusinessState) -> str:
        req_id = state.get("request_id", "")
        if runtime.get(req_id, {}).get("halted", False):
            runtime.pop(req_id, None)
            return END
        return "save_memory"

    builder.add_edge("execute_agents", "post_execution")
    builder.add_edge("post_execution", "aggregate_response")
    builder.add_conditional_edges(
        "aggregate_response",
        _route_after_aggregate,
        {
            "save_memory": "save_memory",
            END: END,
        },
    )
    builder.add_edge("save_memory", END)

    return builder.compile(checkpointer=checkpointer)


def get_supervisor_mermaid() -> str:
    """Return the Mermaid diagram representing the Supervisor LangGraph workflow."""
    graph = build_supervisor_graph(llm=None)
    return graph.get_graph().draw_mermaid()
