import asyncio
import json
import os
import threading
from contextlib import asynccontextmanager
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.memory_service import MemoryService
from app.contracts.optimization_contracts import OptimizationInput
from app.optimization import run_business_optimization
from app.orchestration.agent_capability_registry import AGENT_REGISTRY
from app.orchestration.agent_executor_registry import get_implemented_agents
from app.orchestration.input_builder import (
    build_optimization_input,
    extract_agent_data,
)
from app.orchestration.llm_config import (
    get_context_window_config,
    get_llm,
    validate_user_query_length,
)
from app.orchestration.response_aggregator import aggregate_final_response
from app.orchestration.run_supervisor import stream_supervisor
from app.orchestration.supervisor_graph import get_supervisor_mermaid
from app.orchestration.workflow_logger import (
    WorkflowTraceLogger,
    list_run_logs,
    read_run_log,
)
from app.shared.logging import configure_logging

load_dotenv()

memory_service = MemoryService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    yield
    memory_service.close()


app = FastAPI(
    title="BASEER (بصير) — Business Decision OS API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class WorkflowRunRequest(BaseModel):
    user_query: str = Field(min_length=1)
    use_memory: bool = True
    preview_scenarios: bool = False


class DecisionRequest(BaseModel):
    scenario_id: str = Field(min_length=1)
    decision: Literal["approved", "rejected", "revision_requested"]
    notes: str = ""
    user_query: str = ""
    objective: str = ""


def _serialize_sse(event_type: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event_type}\ndata: {payload}\n\n"


def _to_json_value(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _to_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json_value(v) for v in value]
    return value


def _json_safe(value: Any) -> Any:
    return json.loads(
        json.dumps(_to_json_value(value), ensure_ascii=False, default=str)
    )


@app.get("/api/health")
def health_check():
    implemented = sorted(get_implemented_agents())
    registry_summary = {
        agent: {
            "capabilities_count": len(info["capabilities"]),
            "capabilities": info["capabilities"],
            "implemented": agent in implemented,
        }
        for agent, info in AGENT_REGISTRY.items()
    }
    return {
        "status": "ok",
        "implemented_agents": implemented,
        "agents": registry_summary,
        "env_status": {
            "groq": bool(os.getenv("GROQ_API_KEY")),
            "gemini": bool(os.getenv("GEMINI_API_KEY")),
            "openrouter": bool(os.getenv("OPENROUTER_API_KEY")),
            "database": bool(os.getenv("DATABASE_URL")),
        },
        "context_window": get_context_window_config(),
    }


@app.get("/api/graph/mermaid")
def get_mermaid_diagram():
    return {"mermaid": get_supervisor_mermaid()}


@app.get("/api/logs")
def get_workflow_logs(limit: int = 30):
    return {"logs": list_run_logs(limit=limit)}


@app.get("/api/logs/{filename}")
def get_workflow_log_detail(filename: str):
    content = read_run_log(filename)
    if content is None:
        raise HTTPException(status_code=404, detail="Log file not found")
    return {"filename": filename, "content": content}


@app.get("/api/memory/workflows")
def list_memory_workflows():
    try:
        return {"workflows": memory_service.list_workflows()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/memory/workflows/{request_id}")
def get_memory_workflow_detail(request_id: str):
    try:
        detail = memory_service.get_workflow_detail(request_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    if detail is None:
        raise HTTPException(status_code=404, detail="Workflow not found")
    return detail


@app.post("/api/workflows/{request_id}/decision")
def save_workflow_decision(request_id: str, body: DecisionRequest):
    try:
        saved = memory_service.save_decision(
            request_id=request_id,
            scenario_id=body.scenario_id,
            decision=body.decision,
            notes=body.notes,
            user_query=body.user_query,
            objective=body.objective,
        )
        return {"status": "saved", "decision": saved}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/workflows/stream")
async def stream_workflow(body: WorkflowRunRequest):
    query = body.user_query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="user_query cannot be empty.")

    try:
        validate_user_query_length(query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

    def push_event(event_type: str, data: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, (event_type, data))

    def worker() -> None:
        trace_logger = WorkflowTraceLogger(user_query=query)
        trace_logger.start()
        final_state: dict[str, Any] = {}

        def handle_task_event(evt: dict[str, Any]) -> None:
            trace_logger.log_task_event(evt)
            push_event("task_event", evt)

        try:
            llm = get_llm()
            resolver = None
            manager = None
            if body.use_memory:
                resolver, manager = memory_service.get_resolver_and_manager(llm)

            push_event("workflow_started", {"user_query": query})

            for node_name, node_update, merged_state in stream_supervisor(
                llm=llm,
                user_query=query,
                optimization_engine=run_business_optimization,
                memory_resolver=resolver,
                memory_manager=manager,
                on_task_event=handle_task_event,
            ):
                final_state = merged_state
                trace_logger.log_node_completed(node_name, node_update, merged_state)
                push_event(
                    "node_completed",
                    {
                        "node": node_name,
                        "request_id": merged_state.get("request_id"),
                        "update": _json_safe(node_update),
                    },
                )

            # When Scenario Preview is explicitly enabled, ensure Optimization Deck
            # always renders simulated scenarios even if the query omitted "optimize".
            is_non_analysis = (
                final_state.get("final_response_data", {}).get("workflow_status")
                in (
                    "out_of_scope",
                    "needs_clarification",
                    "security_blocked",
                    "unsupported_action",
                )
                or final_state.get("request", {}).get("intent_type")
                in (
                    "greeting_or_help",
                    "needs_clarification",
                    "out_of_scope",
                    "security_blocked",
                    "unsupported_action",
                )
            )
            if (
                body.preview_scenarios
                and not is_non_analysis
                and not final_state.get("optimization_results")
                and final_state.get("request")
            ):
                req_dict = final_state["request"]
                opt_input = OptimizationInput(
                    request_id=final_state.get("request_id", ""),
                    objective=req_dict.get("objective", query),
                    constraints=req_dict.get("constraints", {}),
                    decision_variables=req_dict.get("decision_variables", []),
                    agent_results=build_optimization_input(
                        request=type("R", (), {
                            "objective": req_dict.get("objective", query),
                            "constraints": req_dict.get("constraints", {}),
                            "decision_variables": req_dict.get("decision_variables", []),
                        })(),
                        request_id=final_state.get("request_id", ""),
                        agent_results=final_state.get("agent_results", {}),
                    ).agent_results,
                )
                opt_output = run_business_optimization(opt_input)
                final_state = {
                    **final_state,
                    "optimization_results": opt_output.model_dump(mode="json"),
                    "scenarios": [s.model_dump(mode="json") for s in opt_output.scenarios],
                    "pending_components": [
                        c for c in final_state.get("pending_components", [])
                        if c != "Optimization"
                    ],
                }
                final_resp = aggregate_final_response(final_state)
                final_state["final_response_data"] = final_resp.model_dump(mode="json")
                final_state["final_response"] = (
                    final_resp.executive_summary or final_resp.overview
                )

            log_path = trace_logger.finish(final_state=final_state)
            payload = _json_safe(final_state)
            if log_path is not None:
                payload["log_file"] = str(log_path)
            push_event("workflow_completed", payload)
        except Exception as exc:
            trace_logger.finish(final_state=final_state, error=exc)
            push_event("workflow_error", {"error": str(exc)})
        finally:
            trace_logger.finish(final_state=final_state)
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=worker, daemon=True).start()

    async def event_generator():
        while True:
            item = await queue.get()
            if item is None:
                break
            event_type, data = item
            yield _serialize_sse(event_type, data)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


class ReoptimizeRequest(BaseModel):
    budget: float | None = None
    marketing_budget: float | None = None
    warehouse_capacity: float | None = None
    min_margin_pct: float | None = None
    min_revenue: float | None = None
    allow_unbounded: bool = False
    objective: str = ""
    agent_results: dict[str, Any] = Field(default_factory=dict)


@app.post("/api/workflows/{request_id}/reoptimize")
def reoptimize_workflow(request_id: str, body: ReoptimizeRequest) -> dict[str, Any]:
    constraints: dict[str, Any] = {}
    if body.budget is not None:
        constraints["budget"] = body.budget
    if body.marketing_budget is not None:
        constraints["marketing_budget"] = body.marketing_budget
    if body.warehouse_capacity is not None:
        constraints["warehouse_capacity"] = body.warehouse_capacity
    if body.min_margin_pct is not None:
        constraints["min_margin_pct"] = body.min_margin_pct
    if body.min_revenue is not None:
        constraints["min_revenue"] = body.min_revenue
    if body.allow_unbounded:
        constraints["allow_unbounded"] = True

    raw_results = body.agent_results or {}
    if not raw_results:
        detail = memory_service.get_workflow_detail(request_id)
        if detail and isinstance(detail.get("department_results"), dict):
            raw_results = detail["department_results"]

    # Avoid double-wrapping when caller already passes agent_name -> list[dict]
    if raw_results and all(isinstance(v, list) for v in raw_results.values()):
        extracted_results = raw_results
    else:
        extracted_results = extract_agent_data(raw_results)

    opt_input = OptimizationInput(
        request_id=request_id,
        objective=body.objective or "Re-optimize business resources under updated constraints",
        constraints=constraints,
        agent_results=extracted_results,
    )
    opt_output = run_business_optimization(opt_input)
    return {
        "status": "ok",
        "optimization": opt_output.model_dump(mode="json"),
    }
