import json
import threading
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from app.memory.business_memory_store import BusinessMemoryStore
from app.memory.memory_context_resolver import MemoryContextResolver
from app.memory.memory_embedder import MemoryEmbedder
from app.memory.memory_manager import MemoryManager
from app.memory.memory_retriever import MemoryRetriever
from app.memory.memory_schemas import BusinessMemory
from app.memory.memory_writer import MemoryWriter


def _safe_json_loads(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


class MemoryService:
    """
    Thread-safe, lazy wrapper around the local Qdrant BusinessMemoryStore.

    The SentenceTransformer embedder is loaded only when semantic retrieval
    or semantic memory writes are requested, keeping server startup fast.
    """

    def __init__(self, storage_path: str = "storage/business_memory"):
        self.storage_path = storage_path
        self._lock = threading.RLock()
        self._store: BusinessMemoryStore | None = None
        self._embedder: MemoryEmbedder | None = None
        self._writer: MemoryWriter | None = None
        self._retriever: MemoryRetriever | None = None
        self._manager: MemoryManager | None = None

    def ensure_store(self) -> BusinessMemoryStore:
        with self._lock:
            if self._store is None:
                self._store = BusinessMemoryStore(
                    storage_path=self.storage_path
                )
            return self._store

    def _ensure_embedder_pipeline(self):
        with self._lock:
            store = self.ensure_store()
            if self._embedder is None:
                self._embedder = MemoryEmbedder()
            if self._writer is None:
                self._writer = MemoryWriter(
                    store=store,
                    embedder=self._embedder,
                )
            if self._retriever is None:
                self._retriever = MemoryRetriever(
                    store=store,
                    embedder=self._embedder,
                )
            if self._manager is None:
                self._manager = MemoryManager(writer=self._writer)
            return self._writer, self._retriever, self._manager

    def get_resolver_and_manager(self, llm):
        _, retriever, manager = self._ensure_embedder_pipeline()
        resolver = MemoryContextResolver(llm=llm, retriever=retriever)
        return resolver, manager

    def list_workflows(self) -> list[dict[str, Any]]:
        with self._lock:
            store = self.ensure_store()
            records, _ = store.client.scroll(
                collection_name=store.collection_name,
                limit=500,
                with_payload=True,
                with_vectors=False,
            )

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            payload = record.payload or {}
            req_id = payload.get("request_id")
            if req_id:
                grouped[req_id].append(payload)

        workflows: list[dict[str, Any]] = []
        for req_id, items in grouped.items():
            # Sort records chronologically so latest decision wins
            items.sort(key=lambda x: x.get("created_at", ""))
            first = items[0]
            last = items[-1]

            departments: set[str] = set()
            workflow_status = "completed"
            decision_status: str | None = None
            user_query = first.get("user_query", "")
            objective = first.get("objective", "")
            final_overview = ""

            for item in items:
                mem_type = item.get("memory_type")
                dept = item.get("department")
                if dept:
                    departments.add(str(dept))
                parsed = _safe_json_loads(item.get("content"))

                if mem_type == "business_request" and isinstance(parsed, dict):
                    user_query = parsed.get("user_query") or user_query
                    objective = parsed.get("objective") or objective
                    for d in parsed.get("departments") or []:
                        departments.add(str(d))
                elif mem_type == "final_summary" and isinstance(parsed, dict):
                    workflow_status = parsed.get("workflow_status", workflow_status)
                    final_overview = parsed.get("overview", final_overview)
                elif mem_type == "business_decision" and isinstance(parsed, dict):
                    decision_status = parsed.get("decision")

            workflows.append({
                "request_id": req_id,
                "user_query": user_query,
                "objective": objective,
                "created_at": last.get("created_at", ""),
                "departments": sorted(departments),
                "workflow_status": workflow_status,
                "decision_status": decision_status,
                "overview": final_overview,
                "records_count": len(items),
                "memory_types": sorted({
                    str(item.get("memory_type", ""))
                    for item in items
                }),
            })

        workflows.sort(key=lambda w: w.get("created_at", ""), reverse=True)
        return workflows

    def get_workflow_detail(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            store = self.ensure_store()
            memories = store.get_memories_by_request_id(request_id)

        if not memories:
            return None

        memories.sort(key=lambda m: m.created_at)

        detail: dict[str, Any] = {
            "request_id": request_id,
            "user_query": memories[0].user_query,
            "objective": memories[0].objective,
            "created_at": memories[0].created_at.isoformat(),
            "request": None,
            "department_results": {},
            "prediction": None,
            "optimization": None,
            "final_response_data": None,
            "final_response": "",
            "decisions": [],
        }

        for memory in memories:
            parsed = _safe_json_loads(memory.content)
            if memory.memory_type == "business_request" and isinstance(parsed, dict):
                detail["request"] = parsed
                detail["user_query"] = parsed.get("user_query") or detail["user_query"]
                detail["objective"] = parsed.get("objective") or detail["objective"]
            elif memory.memory_type == "department_result" and isinstance(parsed, dict):
                key = (
                    parsed.get("task_id")
                    or (memory.metadata or {}).get("task_id")
                    or memory.agent_name
                    or memory.memory_id
                )
                detail["department_results"][key] = parsed
            elif memory.memory_type == "prediction" and isinstance(parsed, dict):
                detail["prediction"] = parsed
            elif memory.memory_type == "optimization" and isinstance(parsed, dict):
                detail["optimization"] = parsed
            elif memory.memory_type == "final_summary" and isinstance(parsed, dict):
                detail["final_response_data"] = parsed
                detail["final_response"] = (
                    parsed.get("executive_summary")
                    or parsed.get("overview")
                    or ""
                )
            elif memory.memory_type == "business_decision" and isinstance(parsed, dict):
                detail["decisions"].append({
                    **parsed,
                    "memory_id": memory.memory_id,
                    "created_at": memory.created_at.isoformat(),
                })

        return detail

    def save_decision(
        self,
        request_id: str,
        scenario_id: str,
        decision: str,
        notes: str = "",
        user_query: str = "",
        objective: str = "",
    ) -> dict[str, Any]:
        payload = {
            "request_id": request_id,
            "scenario_id": scenario_id,
            "decision": decision,
            "notes": notes,
            "decided_at": datetime.now(timezone.utc).isoformat(),
        }

        content = json.dumps(payload, ensure_ascii=False, indent=2)
        memory = BusinessMemory(
            memory_id=f"{request_id}_business_decision_{uuid.uuid4().hex[:8]}",
            request_id=request_id,
            memory_type="business_decision",
            content=content,
            user_query=user_query or f"Executive decision on workflow {request_id}",
            objective=objective or f"Scenario {scenario_id} marked as {decision}",
            metadata={
                "source": "executive_ui",
                "scenario_id": scenario_id,
                "decision": decision,
            },
        )

        with self._lock:
            store = self.ensure_store()
            if self._writer is not None:
                saved_id = self._writer.write_memory(memory)
            else:
                # Avoid blocking UI approvals on a cold model download if embedder isn't loaded yet
                store.save_memory(memory, [0.0] * store.vector_size)
                saved_id = memory.memory_id

        return {
            **payload,
            "memory_id": saved_id,
        }

    def close(self) -> None:
        with self._lock:
            if self._store is not None:
                try:
                    self._store.close()
                finally:
                    self._store = None
