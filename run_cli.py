import argparse
import logging
import sys
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.memory.business_memory_store import BusinessMemoryStore
from app.memory.memory_context_resolver import MemoryContextResolver
from app.memory.memory_embedder import MemoryEmbedder
from app.memory.memory_manager import MemoryManager
from app.memory.memory_retriever import MemoryRetriever
from app.memory.memory_writer import MemoryWriter
from app.orchestration.llm_config import get_llm
from app.orchestration.run_supervisor import (
    get_supervisor_mermaid,
    stream_supervisor,
)
from app.orchestration.workflow_logger import WorkflowTraceLogger
from app.shared.logging import configure_logging


def list_stored_workflows(store: BusinessMemoryStore) -> None:
    """List all historical workflows stored in the local Qdrant memory store."""
    records, _ = store.client.scroll(
        collection_name=store.collection_name,
        limit=200,
        with_payload=True,
        with_vectors=False,
    )

    if not records:
        print("\n[Memory] No past questions or workflows are stored yet.\n")
        return

    grouped = defaultdict(list)
    for record in records:
        payload = record.payload or {}
        req_id = payload.get("request_id", "unknown")
        grouped[req_id].append(payload)

    print(f"\n=== STORED MEMORY WORKFLOWS ({len(grouped)}) ===")
    for idx, (req_id, items) in enumerate(grouped.items(), start=1):
        first = items[0]
        mem_types = sorted({item.get("memory_type", "unknown") for item in items})
        print(f"\n{idx}. request_id : {req_id}")
        print(f"   user_query : {first.get('user_query', '')}")
        print(f"   objective  : {first.get('objective', '')}")
        print(f"   created_at : {first.get('created_at', '')}")
        print(f"   records    : {len(items)} ({', '.join(mem_types)})")
    print("")


def _run_with_streaming(
    llm,
    query: str,
    memory_resolver=None,
    memory_manager=None,
) -> dict:
    """Run the LangGraph supervisor while printing node progress live."""
    print("\nRunning LangGraph supervisor workflow...")
    trace_logger = WorkflowTraceLogger(user_query=query)
    trace_logger.start()
    final_state: dict = {}

    try:
        for node_name, update, merged_state in stream_supervisor(
            llm=llm,
            user_query=query,
            memory_resolver=memory_resolver,
            memory_manager=memory_manager,
            on_task_event=trace_logger.log_task_event,
        ):
            final_state = merged_state
            trace_logger.log_node_completed(node_name, update, merged_state)
            extra = ""
            if node_name == "resolve_memory":
                status = merged_state.get("memory_context", {}).get(
                    "resolution_status", "not_needed"
                )
                extra = f" (status={status})"
            elif node_name == "plan_tasks":
                extra = f" ({len(update.get('execution_plan', []))} task(s))"
            elif node_name == "route_tasks":
                extra = f" -> {update.get('selected_agents', [])}"
            elif node_name == "aggregate_response":
                wf_status = merged_state.get("final_response_data", {}).get(
                    "workflow_status", "unknown"
                )
                extra = f" (workflow_status={wf_status})"
            elif node_name == "save_memory":
                saved = merged_state.get("memory_context", {}).get("saved_memory_ids")
                if saved is not None:
                    extra = f" (saved={len(saved)})"
            print(f"  [LangGraph] Completed node: {node_name}{extra}", flush=True)
    except Exception as exc:
        trace_logger.finish(final_state=final_state, error=exc)
        raise
    finally:
        log_path = trace_logger.finish(final_state=final_state)
        if log_path is not None:
            try:
                display_path = log_path.resolve().relative_to(Path.cwd().resolve())
            except ValueError:
                display_path = log_path
            print(f"  Trace log saved: {display_path}", flush=True)

    return final_state


def print_workflow_trace(state: dict) -> None:
    """Print every orchestration stage and final response in a readable format."""
    print("\n" + "=" * 70)
    print(f"REQUEST ID: {state.get('request_id', '')}")
    print("=" * 70)

    # 1. Memory Context
    mem = state.get("memory_context") or {}
    print("\n=== 1. MEMORY CONTEXT ===")
    if mem:
        print(f"  reference_detected  : {mem.get('reference_detected', False)}")
        print(f"  resolution_status   : {mem.get('resolution_status', 'not_needed')}")
        print(f"  selected_request_id : {mem.get('selected_request_id')}")
        print(f"  resolution_reason   : {mem.get('resolution_reason', '')}")
        print(f"  total_memories      : {mem.get('total_memories', 0)}")
    else:
        print("  (memory disabled or empty)")

    # 2. Request Understanding
    req = state.get("request") or {}
    print("\n=== 2. REQUEST UNDERSTANDING ===")
    if req:
        print(f"  objective             : {req.get('objective', '')}")
        print(f"  time_period           : {req.get('time_period')}")
        print(f"  departments           : {req.get('departments', [])}")
        print(f"  constraints           : {req.get('constraints', {})}")
        print(f"  requires_prediction   : {req.get('requires_prediction', False)}")
        print(f"  requires_optimization : {req.get('requires_optimization', False)}")
        if req.get("forecast_targets"):
            print(f"  forecast_targets      : {req.get('forecast_targets')}")
        if req.get("decision_variables"):
            print(f"  decision_variables    : {req.get('decision_variables')}")
    else:
        print("  (request understanding did not complete)")

    # 3. Task Decomposition, Routing & Status
    plan = state.get("execution_plan") or []
    print(f"\n=== 3. TASK DECOMPOSITION, ROUTING & STATUS ({len(plan)} task(s)) ===")
    if plan:
        for task in plan:
            print(
                f"  - [{task.get('status', 'unknown').upper()}] "
                f"{task.get('task_id')} -> {task.get('assigned_agent')} "
                f"| capability: {task.get('required_capability')} "
                f"| deps: {task.get('dependencies', [])}"
            )
            print(f"      desc: {task.get('description', '')}")
    else:
        print("  (no department tasks generated)")

    # 4. Pending Components & Errors
    pending = state.get("pending_components") or []
    errors = state.get("errors") or []
    print("\n=== 4. PENDING COMPONENTS & ERRORS ===")
    print(f"  pending_components : {pending}")
    print(f"  errors             : {errors}")

    # 5. Final Aggregated Response
    print("\n=== 5. FINAL AGGREGATED RESPONSE ===")
    print(state.get("final_response", "(no final response generated)"))

    # 6. Memory Saved
    print("\n=== 6. MEMORY SAVED ===")
    saved_ids = mem.get("saved_memory_ids")
    if saved_ids is not None:
        print(f"  saved_count : {len(saved_ids)}")
        for mid in saved_ids:
            print(f"  - {mid}")
    else:
        print("  (memory saving skipped or failed)")

    print("=" * 70 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive CLI runner for BASEER (بصير) — AI Business Decision System."
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run a single business question and exit.",
    )
    parser.add_argument(
        "--list-memory",
        action="store_true",
        help="Display all past questions/workflows stored in Qdrant memory and exit.",
    )
    parser.add_argument(
        "--mermaid",
        action="store_true",
        help="Print the Mermaid diagram of the LangGraph supervisor workflow and exit.",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Run without loading Qdrant memory / SentenceTransformer embedder.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable INFO logging for internal orchestration and agent calls.",
    )
    args = parser.parse_args()

    if args.mermaid:
        print(get_supervisor_mermaid())
        return

    configure_logging()

    if args.verbose:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(name)s %(levelname)s %(message)s",
        )

    store = None
    memory_resolver = None
    memory_manager = None

    try:
        if args.list_memory:
            store = BusinessMemoryStore()
            list_stored_workflows(store)
            return

        llm = get_llm()

        if not args.no_memory:
            print("Loading local business memory (Qdrant + multilingual embedder)...")
            store = BusinessMemoryStore()
            embedder = MemoryEmbedder()
            writer = MemoryWriter(store=store, embedder=embedder)
            retriever = MemoryRetriever(store=store, embedder=embedder)
            memory_manager = MemoryManager(writer=writer)
            memory_resolver = MemoryContextResolver(llm=llm, retriever=retriever)

        if args.query:
            state = _run_with_streaming(
                llm=llm,
                query=args.query,
                memory_resolver=memory_resolver,
                memory_manager=memory_manager,
            )
            print_workflow_trace(state)
            return

        # Interactive loop
        print("\nBASEER (بصير) — AI Business Decision System (LangGraph)")
        print("Type 'memory' to view past questions, or 'exit' to quit.\n")
        while True:
            try:
                query = input("Ask a business question: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not query:
                continue
            if query.lower() in ("exit", "quit"):
                print("Goodbye!")
                break
            if query.lower() == "memory":
                if store is None:
                    print("\n[Memory] Memory is disabled (--no-memory).\n")
                else:
                    list_stored_workflows(store)
                continue

            state = _run_with_streaming(
                llm=llm,
                query=query,
                memory_resolver=memory_resolver,
                memory_manager=memory_manager,
            )
            print_workflow_trace(state)

    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    main()
