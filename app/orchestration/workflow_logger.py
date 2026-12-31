import json
import logging
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.shared.logging import LOG_FORMAT, resolve_runs_dir

SCOPED_LOGGER_NAMES = (
    "app.agents",
    "app.orchestration.llm_config",
    "app.orchestration.query_guardrails",
)

_LEVEL_LOCK = threading.Lock()
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.log$")


def _as_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        return dumped if isinstance(dumped, dict) else {}
    if isinstance(value, dict):
        return value
    return {}


def _truncate(value: Any, limit: int = 400) -> str:
    text = str(value).replace("\r", " ").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _summarize_tool_result_status(result: Any) -> str:
    if result is None:
        return "no_result"
    if isinstance(result, dict):
        if result.get("error"):
            return f"error: {_truncate(result.get('error'), 120)}"
        return "ok"
    text = str(result).strip()
    if not text:
        return "empty"
    if text.lower().startswith(("error", "tool execution failed", "exception")):
        return f"error: {_truncate(text, 120)}"
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and parsed.get("error"):
            return f"error: {_truncate(parsed.get('error'), 120)}"
    except Exception:
        pass
    return "ok"


def _extract_pnl_headline(pnl: Any) -> dict[str, Any]:
    if not isinstance(pnl, dict):
        return {}
    keys = (
        "gross_revenue",
        "net_revenue",
        "revenue",
        "total_revenue",
        "discounts",
        "refunds",
        "product_cost",
        "cogs",
        "total_expenses",
        "operating_expenses",
        "marketing_cost",
        "net_profit",
        "gross_margin",
        "net_margin",
        "net_profit_margin",
    )
    headline = {k: pnl[k] for k in keys if k in pnl}
    if headline:
        return headline
    return {k: v for k, v in list(pnl.items())[:10] if not isinstance(v, (dict, list))}


def _extract_sales_stats(result_payload: Any) -> dict[str, Any]:
    if not isinstance(result_payload, dict):
        return {}
    stats: dict[str, Any] = {}
    for key, val in result_payload.items():
        if key == "filters":
            continue
        if isinstance(val, (str, int, float, bool)) or val is None:
            stats[key] = val
        elif isinstance(val, list):
            stats[f"{key}_count"] = len(val)
        elif isinstance(val, dict):
            stats[f"{key}_keys"] = list(val.keys())[:8]
    return stats


def extract_agent_trace_details(
    agent_name: str,
    task_type: str,
    result: Any,
) -> dict[str, Any]:
    """
    Extract a normalized, human-readable trace dictionary from any agent output.

    Supports ``FinanceAgent``, ``MarketingAgent``, ``SalesAgent``, and
    ``InventoryAgent`` output shapes (either Pydantic ``AgentOutput`` or dict).
    """
    payload = _as_dict(result)
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}

    details: dict[str, Any] = {
        "agent_name": agent_name or payload.get("agent_name", "UnknownAgent"),
        "task_type": task_type or "",
        "status": payload.get("status", "unknown"),
        "summary": payload.get("summary", ""),
        "execution_mode": None,
        "tools_used": [],
        "tool_calls": [],
        "findings": payload.get("findings") or [],
        "assumptions": payload.get("assumptions") or [],
        "risks": payload.get("risks") or [],
        "recommendations": payload.get("recommendations") or [],
        "errors": payload.get("errors") or [],
        "extra": {},
    }

    normalized = (details["agent_name"] or "").lower()

    if "finance" in normalized:
        exec_mode = metrics.get("execution_mode")
        details["execution_mode"] = exec_mode
        summary_block = metrics.get("tool_execution_summary")
        if isinstance(summary_block, dict):
            tools_used = list(summary_block.get("tools_used") or [])
            details["tools_used"] = tools_used
            details["extra"]["tool_execution_summary"] = {
                "total_calls": summary_block.get("total_calls", len(tools_used)),
                "succeeded": summary_block.get("succeeded", 0),
                "failed": summary_block.get("failed", 0),
                "final_analysis_received": summary_block.get("final_analysis_received"),
            }
        headline_pnl = _extract_pnl_headline(metrics.get("pnl"))
        if headline_pnl:
            details["extra"]["pnl"] = headline_pnl

    elif "marketing" in normalized:
        raw_calls = data.get("tool_calls")
        if isinstance(raw_calls, list):
            formatted_calls = []
            tools_used = []
            for call in raw_calls:
                if not isinstance(call, dict):
                    continue
                t_name = call.get("tool_name") or call.get("name") or "unknown_tool"
                tools_used.append(t_name)
                formatted_calls.append(
                    {
                        "tool_name": t_name,
                        "arguments": call.get("arguments") or call.get("args") or {},
                        "status": _summarize_tool_result_status(call.get("result")),
                    }
                )
            details["tool_calls"] = formatted_calls
            details["tools_used"] = tools_used
        final_resp = data.get("final_response")
        if final_resp:
            details["extra"]["final_response_excerpt"] = _truncate(final_resp, 500)

    elif "sales" in normalized:
        tool_name = data.get("tool")
        if tool_name:
            details["tools_used"] = [str(tool_name)]
            details["extra"]["tool"] = str(tool_name)
        inner = data.get("result")
        if isinstance(inner, dict):
            if inner.get("filters") is not None:
                details["extra"]["filters"] = inner.get("filters")
            stats = _extract_sales_stats(inner)
            if stats:
                details["extra"]["result_stats"] = stats

    elif "inventory" in normalized:
        if task_type:
            inferred_tool = task_type if task_type.endswith("_tool") else f"{task_type}_tool"
            details["tools_used"] = [inferred_tool]
        if "record_count" in data:
            details["extra"]["record_count"] = data.get("record_count")
        if "as_of_date" in data:
            details["extra"]["as_of_date"] = data.get("as_of_date")
        result_counts: dict[str, Any] = {}
        for key, value in data.items():
            if key.endswith("_results") or key.endswith("_items"):
                if isinstance(value, (list, dict)):
                    result_counts[key] = len(value)
        if result_counts:
            details["extra"]["result_counts"] = result_counts

    return details


class _ScopedTraceHandler(logging.Handler):
    """Forward internal logger messages into a single WorkflowTraceLogger file."""

    def __init__(self, trace_logger: "WorkflowTraceLogger") -> None:
        super().__init__(level=logging.INFO)
        self._trace_logger = trace_logger
        self.setFormatter(logging.Formatter(LOG_FORMAT))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
            self._trace_logger.log_internal_line(message)
        except Exception:
            pass


class WorkflowTraceLogger:
    """
    Writes a readable, UTF-8 execution trace file for a single BASEER workflow run.

    Captures:
    - Supervisor LangGraph nodes (memory, understanding, planning, routing,
      agent execution, post-execution, aggregation, memory saving)
    - Task start / completion / failure / blocked events with timings
    - Internal logs emitted under ``app.agents`` and ``app.orchestration.llm_config``
    - Per-agent internal tool usage, arguments, execution mode, findings,
      assumptions, risks, recommendations, and errors
    """

    def __init__(
        self,
        user_query: str,
        log_dir: str | Path | None = None,
        request_id: str | None = None,
    ) -> None:
        self.user_query = user_query
        self.log_dir = log_dir
        self.request_id = request_id or ""
        self.log_path: Path | None = None

        self._lock = threading.Lock()
        self._started_at: float | None = None
        self._handler: _ScopedTraceHandler | None = None
        self._task_types: dict[str, str] = {}
        self._finished = False

    def _safe_write(self, content: str) -> None:
        if self.log_path is None:
            return
        try:
            with self._lock:
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(content)
        except Exception:
            pass

    def _ensure_scoped_logger_levels(self) -> None:
        with _LEVEL_LOCK:
            for name in SCOPED_LOGGER_NAMES:
                target = logging.getLogger(name)
                if target.getEffectiveLevel() > logging.INFO:
                    target.setLevel(logging.INFO)

    def start(self, request_id: str | None = None) -> Path:
        """Create the trace file, write header, and attach scoped log handlers."""
        if request_id:
            self.request_id = request_id
        short_id = (
            re.sub(r"[^A-Za-z0-9]", "", self.request_id)[:8]
            if self.request_id
            else uuid.uuid4().hex[:8]
        )
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._started_at = time.perf_counter()

        try:
            runs_dir = resolve_runs_dir(self.log_dir)
            candidate = runs_dir / f"{timestamp}_{short_id}.log"
            counter = 1
            while candidate.exists():
                candidate = runs_dir / f"{timestamp}_{short_id}_{counter}.log"
                counter += 1
            self.log_path = candidate

            header = (
                "=" * 78 + "\n"
                "BASEER (بصير) — WORKFLOW EXECUTION TRACE\n"
                f"started_at : {datetime.now().isoformat(timespec='seconds')}\n"
                f"request_id : {self.request_id or '(pending)'}\n"
                f"user_query : {self.user_query}\n"
                + "=" * 78 + "\n"
            )
            with self._lock:
                self.log_path.write_text(header, encoding="utf-8")
        except Exception:
            self.log_path = None

        self._ensure_scoped_logger_levels()
        self._handler = _ScopedTraceHandler(self)
        for name in SCOPED_LOGGER_NAMES:
            logging.getLogger(name).addHandler(self._handler)

        return self.log_path if self.log_path is not None else Path()

    def _detach_handler(self) -> None:
        if self._handler is None:
            return
        handler = self._handler
        self._handler = None
        for name in SCOPED_LOGGER_NAMES:
            try:
                logging.getLogger(name).removeHandler(handler)
            except Exception:
                pass
        try:
            handler.close()
        except Exception:
            pass

    def log_internal_line(self, formatted_line: str) -> None:
        self._safe_write(f"  [INTERNAL] {formatted_line}\n")

    def log_task_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("event", "task_event")
        task_id = event.get("task_id", "unknown")
        agent_name = event.get("agent_name", "unknown")
        capability = event.get("capability")
        if capability:
            self._task_types[str(task_id)] = str(capability)

        if event_type == "task_started":
            deps = event.get("dependencies") or []
            desc = event.get("description") or ""
            line = (
                f"\n[TASK STARTED] {task_id} -> {agent_name} "
                f"| capability={capability or 'unknown'} | deps={deps}\n"
            )
            if desc:
                line += f"  description: {desc}\n"
            self._safe_write(line)

        elif event_type == "task_completed":
            status = event.get("status", "unknown")
            duration_s = event.get("duration_s")
            tools_used = event.get("tools_used") or []
            summary = _truncate(event.get("summary", ""), 300)
            dur_str = f"{duration_s:.2f}s" if isinstance(duration_s, (int, float)) else "n/a"
            line = (
                f"[TASK COMPLETED] {task_id} -> {agent_name} "
                f"| status={status} | duration={dur_str} | tools={tools_used}\n"
            )
            if summary:
                line += f"  summary: {summary}\n"
            self._safe_write(line)

        elif event_type == "task_failed":
            duration_s = event.get("duration_s")
            dur_str = f"{duration_s:.2f}s" if isinstance(duration_s, (int, float)) else "n/a"
            error = event.get("error", "")
            self._safe_write(
                f"[TASK FAILED] {task_id} -> {agent_name} | duration={dur_str}\n"
                f"  error: {error}\n"
            )

        elif event_type == "task_blocked":
            deps = event.get("dependencies") or []
            self._safe_write(
                f"[TASK BLOCKED] {task_id} -> {agent_name} | blocked_by={deps}\n"
            )

    def _format_agent_section(
        self,
        task_id: str,
        raw_result: Any,
        task_type: str,
    ) -> str:
        agent_name = _as_dict(raw_result).get("agent_name", "UnknownAgent")
        details = extract_agent_trace_details(agent_name, task_type, raw_result)

        lines = [
            f"\n  --- AGENT: {details['agent_name']} (task={task_id}) ---",
            f"  status         : {details['status']}",
            f"  task_type      : {details['task_type'] or 'n/a'}",
        ]
        if details["execution_mode"]:
            lines.append(f"  execution_mode : {details['execution_mode']}")
        lines.append(f"  tools_used     : {details['tools_used']}")

        if details["tool_calls"]:
            lines.append("  tool_calls     :")
            for idx, tc in enumerate(details["tool_calls"], start=1):
                args_str = json.dumps(tc.get("arguments", {}), ensure_ascii=False, default=str)
                lines.append(
                    f"    {idx}. {tc.get('tool_name')} | status={tc.get('status')} | args={_truncate(args_str, 300)}"
                )

        if details["extra"]:
            for key, val in details["extra"].items():
                if key == "final_response_excerpt":
                    lines.append(f"  final_response : {val}")
                else:
                    val_str = json.dumps(val, ensure_ascii=False, default=str)
                    lines.append(f"  {key:<15}: {_truncate(val_str, 500)}")

        if details["summary"]:
            lines.append(f"  summary        : {_truncate(details['summary'], 500)}")

        if details["findings"]:
            lines.append(f"  findings ({len(details['findings'])}) :")
            for finding in details["findings"]:
                f_dict = _as_dict(finding)
                title = f_dict.get("title", "")
                desc = _truncate(f_dict.get("description", ""), 240)
                lines.append(f"    - {title}: {desc}")

        if details["assumptions"]:
            lines.append(f"  assumptions ({len(details['assumptions'])}) :")
            for item in details["assumptions"]:
                lines.append(f"    - {_truncate(item, 220)}")

        if details["risks"]:
            lines.append(f"  risks ({len(details['risks'])}) :")
            for item in details["risks"]:
                lines.append(f"    - {_truncate(item, 220)}")

        if details["recommendations"]:
            lines.append(f"  recommendations ({len(details['recommendations'])}) :")
            for rec in details["recommendations"]:
                r_dict = _as_dict(rec)
                prio = r_dict.get("priority", "medium")
                action = _truncate(r_dict.get("action", ""), 220)
                reason = _truncate(r_dict.get("reason", ""), 200)
                lines.append(f"    - [{prio}] {action} (reason: {reason})")

        if details["errors"]:
            lines.append(f"  errors ({len(details['errors'])}) :")
            for err in details["errors"]:
                e_dict = _as_dict(err)
                code = e_dict.get("code", "ERROR")
                msg = _truncate(e_dict.get("message", str(err)), 300)
                lines.append(f"    - [{code}] {msg}")

        return "\n".join(lines) + "\n"

    def log_node_completed(
        self,
        node_name: str,
        update: dict[str, Any] | None,
        merged_state: dict[str, Any] | None,
    ) -> None:
        state = merged_state or {}
        upd = update or {}

        req_id = state.get("request_id")
        if req_id and not self.request_id:
            self.request_id = str(req_id)

        lines = [
            f"\n{'-' * 78}",
            f"[NODE COMPLETED] {node_name} (request_id={self.request_id or 'pending'})",
        ]

        if node_name == "resolve_memory":
            mem = state.get("memory_context") or {}
            lines.append(f"  reference_detected  : {mem.get('reference_detected', False)}")
            lines.append(f"  resolution_status   : {mem.get('resolution_status', 'not_needed')}")
            lines.append(f"  selected_request_id : {mem.get('selected_request_id')}")
            lines.append(f"  resolution_reason   : {_truncate(mem.get('resolution_reason', ''), 240)}")
            lines.append(f"  total_memories      : {mem.get('total_memories', 0)}")

        elif node_name == "understand_request":
            req = _as_dict(upd.get("request") or state.get("request"))
            lines.append(f"  intent_type           : {req.get('intent_type', 'business_analysis')}")
            lines.append(f"  objective             : {req.get('objective', '')}")
            lines.append(f"  time_period           : {req.get('time_period')}")
            lines.append(f"  departments           : {req.get('departments', [])}")
            lines.append(f"  constraints           : {json.dumps(req.get('constraints', {}), ensure_ascii=False, default=str)}")
            lines.append(f"  requires_prediction   : {req.get('requires_prediction', False)}")
            lines.append(f"  requires_optimization : {req.get('requires_optimization', False)}")
            lines.append(
                f"  complexity            : {req.get('complexity_level', 'low')} "
                f"(score={req.get('complexity_score', 0)}, reasons={req.get('complexity_reasons', [])})"
            )
            lines.append(
                f"  pre_escalation        : {req.get('escalation_level', 'none')} "
                f"(required={req.get('escalation_required', False)}, reasons={req.get('escalation_reasons', [])})"
            )
            if req.get("direct_response"):
                lines.append(f"  direct_response       : {_truncate(req.get('direct_response'), 300)}")
            pending = upd.get("pending_components")
            if pending:
                lines.append(f"  pending_components    : {pending}")

        elif node_name == "plan_tasks":
            plan = upd.get("execution_plan") or state.get("execution_plan") or []
            lines.append(f"  tasks_planned ({len(plan)}) :")
            for task in plan:
                t_dict = _as_dict(task)
                tid = t_dict.get("task_id", "")
                cap = t_dict.get("required_capability", "")
                if tid and cap:
                    self._task_types[str(tid)] = str(cap)
                lines.append(
                    f"    - {tid} | capability={cap} | deps={t_dict.get('dependencies', [])} "
                    f"| desc={_truncate(t_dict.get('description', ''), 200)}"
                )

        elif node_name == "route_tasks":
            plan = upd.get("execution_plan") or state.get("execution_plan") or []
            selected = upd.get("selected_agents") or state.get("selected_agents") or []
            lines.append(f"  selected_agents : {selected}")
            for task in plan:
                t_dict = _as_dict(task)
                tid = t_dict.get("task_id", "")
                cap = t_dict.get("required_capability", "")
                if tid and cap:
                    self._task_types[str(tid)] = str(cap)
                lines.append(
                    f"    - {tid} -> {t_dict.get('assigned_agent')} (capability={cap})"
                )

        elif node_name == "execute_agents":
            results = upd.get("agent_results") or state.get("agent_results") or {}
            plan = state.get("execution_plan") or []
            for task in plan:
                t_dict = _as_dict(task)
                if t_dict.get("task_id") and t_dict.get("required_capability"):
                    self._task_types[str(t_dict["task_id"])] = str(t_dict["required_capability"])
            lines.append(f"  agent_results_count : {len(results)}")
            self._safe_write("\n".join(lines) + "\n")
            for task_id, result in results.items():
                task_type = self._task_types.get(str(task_id), "")
                self._safe_write(self._format_agent_section(str(task_id), result, task_type))
            errors = upd.get("errors") or []
            if errors:
                self._safe_write("  stage_errors:\n" + "\n".join(f"    - {e}" for e in errors) + "\n")
            return

        elif node_name == "post_execution":
            pred = upd.get("prediction_results") or state.get("prediction_results") or {}
            opt = upd.get("optimization_results") or state.get("optimization_results") or {}
            scenarios = upd.get("scenarios") or state.get("scenarios") or []
            pending = upd.get("pending_components") or state.get("pending_components") or []
            lines.append(f"  prediction_keys     : {list(pred.keys()) if isinstance(pred, dict) else []}")
            lines.append(f"  optimization_status : {opt.get('status') if isinstance(opt, dict) else None}")
            lines.append(f"  scenarios_count     : {len(scenarios)}")
            lines.append(f"  pending_components  : {pending}")

        elif node_name == "aggregate_response":
            final_data = _as_dict(state.get("final_response_data"))
            lines.append(f"  workflow_status   : {final_data.get('workflow_status', 'unknown')}")
            if final_data.get("complexity_level"):
                lines.append(f"  complexity_level  : {final_data.get('complexity_level')}")
            lines.append(
                f"  escalation        : {final_data.get('escalation_level', 'none')} "
                f"(required={final_data.get('escalation_required', False)})"
            )
            if final_data.get("escalation_reasons"):
                lines.append(f"  escalation_reasons: {final_data.get('escalation_reasons')}")
            summary = state.get("final_response") or final_data.get("executive_summary") or ""
            if summary:
                lines.append(f"  executive_summary : {_truncate(summary, 500)}")
            errors = state.get("errors") or []
            if errors:
                lines.append(f"  errors ({len(errors)}) :")
                for err in errors:
                    lines.append(f"    - {_truncate(err, 250)}")

        elif node_name == "save_memory":
            mem = state.get("memory_context") or {}
            saved_ids = mem.get("saved_memory_ids")
            if saved_ids is not None:
                lines.append(f"  saved_memory_count : {len(saved_ids)}")
            else:
                lines.append("  saved_memory_count : skipped")

        self._safe_write("\n".join(lines) + "\n")

    def finish(
        self,
        final_state: dict[str, Any] | None = None,
        error: Exception | str | None = None,
    ) -> Path | None:
        """Detach scoped handlers and write the workflow summary footer."""
        try:
            if self._finished:
                return self.log_path
            self._finished = True

            elapsed = (
                time.perf_counter() - self._started_at
                if self._started_at is not None
                else 0.0
            )
            state = final_state or {}
            final_data = _as_dict(state.get("final_response_data"))
            wf_status = final_data.get("workflow_status") or ("failed" if error else "unknown")

            agent_results = state.get("agent_results") or {}
            counts = {"completed": 0, "partial": 0, "failed": 0}
            for res in agent_results.values():
                st = _as_dict(res).get("status")
                if st in counts:
                    counts[st] += 1

            footer_lines = [
                "\n" + "=" * 78,
                "WORKFLOW SUMMARY",
                f"finished_at     : {datetime.now().isoformat(timespec='seconds')}",
                f"request_id      : {state.get('request_id') or self.request_id}",
                f"elapsed_seconds : {elapsed:.2f}s",
                f"workflow_status : {wf_status}",
                (
                    f"agents_summary  : completed={counts['completed']} "
                    f"| partial={counts['partial']} | failed={counts['failed']}"
                ),
            ]
            if error:
                footer_lines.append(f"fatal_error     : {error}")
            all_errors = state.get("errors") or []
            if all_errors:
                footer_lines.append(f"total_errors    : {len(all_errors)}")
            footer_lines.append("=" * 78 + "\n")
            self._safe_write("\n".join(footer_lines))
            return self.log_path
        finally:
            self._detach_handler()


def _parse_log_metadata(path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "filename": path.name,
        "request_id": "",
        "user_query": "",
        "workflow_status": "unknown",
    }
    try:
        size = path.stat().st_size
        meta["size_bytes"] = size
        meta["modified_at"] = datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc
        ).isoformat()
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(2048)
            for line in head.splitlines():
                if line.startswith("request_id : "):
                    meta["request_id"] = line.split(": ", 1)[1].strip()
                elif line.startswith("user_query : "):
                    meta["user_query"] = line.split(": ", 1)[1].strip()
            if size > 2048:
                fh.seek(max(0, size - 2048))
                tail = fh.read()
            else:
                tail = head
            for line in reversed(tail.splitlines()):
                if line.startswith("workflow_status : "):
                    meta["workflow_status"] = line.split(": ", 1)[1].strip()
                    break
    except Exception:
        pass
    return meta


def list_run_logs(
    log_dir: str | Path | None = None,
    limit: int = 30,
) -> list[dict[str, Any]]:
    """Return metadata for recent workflow trace logs, newest first."""
    try:
        runs_dir = resolve_runs_dir(log_dir)
        files = sorted(
            (p for p in runs_dir.iterdir() if p.is_file() and p.suffix == ".log"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return [_parse_log_metadata(path) for path in files[: max(1, limit)]]
    except Exception:
        return []


def read_run_log(
    filename: str,
    log_dir: str | Path | None = None,
) -> str | None:
    """Safely read a single run log file, rejecting path traversal attempts."""
    if not filename or not isinstance(filename, str):
        return None
    if Path(filename).name != filename or not _SAFE_FILENAME_RE.match(filename):
        return None
    try:
        runs_dir = resolve_runs_dir(log_dir).resolve()
        target = (runs_dir / filename).resolve()
        if target.parent != runs_dir or not target.is_file():
            return None
        return target.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
