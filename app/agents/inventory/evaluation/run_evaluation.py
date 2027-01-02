"""
Evaluation runner for the standalone Inventory Agent.

Supports two strictly separated execution modes:
- ``--mode offline``: Runs all 17 deterministic offline scenarios through the
  real LangGraph workflow, real Tools, and real Services with in-memory
  repositories and a deterministic fake LLM (zero Groq API calls, zero DB).
  Reports ``offline_simulated_routing`` and leaves ``live_llm_tool_selection``
  as ``None``.
- ``--mode live``: Runs the 12 live scenarios (11 expected Groq calls + 0 for
  the pre-LLM guardrail) against the real Groq API and live PostgreSQL after
  read-only database preflight checks and controlled batch pacing.

IMPORTANT: Do not import ``unittest`` in this module because
``app.agents.inventory.config.logging.is_logging_enabled()`` disables JSONL
logging when ``unittest`` is loaded in ``sys.modules``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Callable, Optional
import uuid

from sqlalchemy import text

from app.agents.inventory.agent import InventoryAgent
from app.agents.inventory.config.logging import (
    extract_token_usage,
    extract_tool_call_details,
    sanitize_log_text,
)
from app.agents.inventory.evaluation.scenarios import (
    EvaluationScenario,
    build_offline_agent_for_scenario,
    get_scenarios_for_mode,
    validate_agent_output_contract,
    validate_capability_data_sanity,
)
from app.data.db import get_db_engine


DEFAULT_REPORT_PATH = (
    Path(__file__).resolve().parent.parent / "logs" / "evaluation_report.json"
)


@dataclass(frozen=True)
class PreflightStatus:
    """Read-only live database precondition snapshot."""

    db_reachable: bool
    snapshot_count: int = 0
    warehouse_count: int = 0
    product_count: int = 0
    error: Optional[str] = None


class _InstrumentedGraphProxy:
    """
    Transparent wrapper around ``InventoryAgent.graph`` that records invocation
    counts and returned LangChain messages without altering agent behavior.

    Provides mechanistic proof of ``invoke_calls == 0`` for pre-LLM guardrail
    verification in both offline and live modes.
    """

    def __init__(self, wrapped_graph: Any):
        self._wrapped = wrapped_graph
        self.invoke_calls: int = 0
        self.last_messages: list[Any] = []
        self.last_exception: Optional[Exception] = None

    def reset_observation(self) -> None:
        self.invoke_calls = 0
        self.last_messages = []
        self.last_exception = None

    def invoke(self, state: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        self.invoke_calls += 1
        self.last_messages = []
        self.last_exception = None
        try:
            result = self._wrapped.invoke(state, *args, **kwargs)
            if isinstance(result, dict):
                messages = result.get("messages")
                if isinstance(messages, list):
                    self.last_messages = list(messages)
            return result
        except Exception as exc:
            self.last_exception = exc
            raise

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


def check_live_preflight(
    engine_factory: Callable[[], Any] = get_db_engine,
) -> PreflightStatus:
    """
    Execute read-only count queries against PostgreSQL to verify live data
    preconditions before spending any Groq API tokens.
    """
    try:
        engine = engine_factory()
        with engine.connect() as connection:
            snapshot_count = int(
                connection.execute(
                    text("SELECT COUNT(*) FROM inventory.inventory_snapshots;")
                ).scalar_one()
            )
            warehouse_count = int(
                connection.execute(
                    text("SELECT COUNT(*) FROM shared.warehouses;")
                ).scalar_one()
            )
            product_count = int(
                connection.execute(
                    text("SELECT COUNT(*) FROM shared.products;")
                ).scalar_one()
            )
        return PreflightStatus(
            db_reachable=True,
            snapshot_count=snapshot_count,
            warehouse_count=warehouse_count,
            product_count=product_count,
            error=None,
        )
    except Exception as exc:
        return PreflightStatus(
            db_reachable=False,
            snapshot_count=0,
            warehouse_count=0,
            product_count=0,
            error=sanitize_log_text(f"{type(exc).__name__}: {exc}"),
        )


def evaluate_preflight_rule(
    preflight_rule: str,
    preflight: PreflightStatus,
) -> tuple[bool, Optional[str]]:
    """
    Evaluate a scenario's live database precondition.

    For ``products_and_warehouses_non_empty`` (used by ``CAP08_REPLENISHMENT``
    and ``DISAMB_REPLENISH_NOT_REORDER``), the exact Boolean condition is:
        ``product_count > 0 AND warehouse_count > 0``
    ``snapshot_count > 0`` cannot independently satisfy this precondition
    because ``ReplenishmentRequirementService`` requires product and warehouse
    metadata and iterates ``warehouses`` to build
    ``warehouse_replenishment_summary``.
    """
    if preflight_rule == "none":
        return True, None

    if not preflight.db_reachable:
        detail = preflight.error or "connection_failed"
        return False, f"database_unreachable: {detail}"

    if preflight_rule == "snapshots_non_empty":
        if preflight.snapshot_count > 0:
            return True, None
        return False, "no_inventory_snapshots"

    if preflight_rule == "warehouses_non_empty":
        if preflight.warehouse_count > 0:
            return True, None
        return False, "no_warehouses"

    if preflight_rule == "products_and_warehouses_non_empty":
        has_products = preflight.product_count > 0
        has_warehouses = preflight.warehouse_count > 0
        if has_products and has_warehouses:
            return True, None
        if not has_products and not has_warehouses:
            return False, "no_products_and_no_warehouses"
        if not has_products:
            return False, "no_products"
        return False, "no_warehouses"

    raise ValueError(f"Unknown preflight_rule: {preflight_rule!r}")


def _make_check(
    status: str,
    *,
    reason: Optional[str] = None,
    details: Optional[list[str]] = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "details": list(details) if details else [],
    }


def _aggregate_metric(
    scenario_results: list[dict[str, Any]],
    check_key: str,
) -> dict[str, Any]:
    passed = 0
    failed = 0
    not_evaluated = 0

    for item in scenario_results:
        state = item["checks"][check_key]["status"]
        if state == "passed":
            passed += 1
        elif state == "failed":
            failed += 1
        else:
            not_evaluated += 1

    evaluated = passed + failed
    rate_pct = round((passed / evaluated) * 100.0, 2) if evaluated > 0 else None
    return {
        "passed": passed,
        "failed": failed,
        "evaluated": evaluated,
        "not_evaluated": not_evaluated,
        "rate_pct": rate_pct,
    }


def _evaluate_single_scenario(
    scenario: EvaluationScenario,
    *,
    mode: str,
    run_id: str,
    agent: InventoryAgent,
    graph_proxy: _InstrumentedGraphProxy,
    fake_llm: Any = None,
) -> dict[str, Any]:
    agent_input = scenario.to_agent_input(run_id=run_id)
    graph_proxy.reset_observation()

    start = time.perf_counter()
    output = agent.run(agent_input)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    messages = graph_proxy.last_messages
    selected_tool, _ = extract_tool_call_details(messages)
    token_usage = extract_token_usage(messages)
    tool_executed = any(
        getattr(msg, "type", None) == "tool" for msg in messages
    )
    error_codes = [err.code for err in output.errors]

    # 1. Contract Validity (always evaluated)
    contract_ok, contract_violations = validate_agent_output_contract(
        output,
        expected_request_id=agent_input.request_id,
        expected_task_id=agent_input.task_id,
        expected_agent_name="inventory_agent",
        check_sensitive_leakage=True,
    )
    contract_check = _make_check(
        "passed" if contract_ok else "failed",
        details=contract_violations,
    )

    # 2. Execution Validity (always evaluated)
    exec_violations: list[str] = []
    if output.status != scenario.expected_status:
        exec_violations.append(
            f"Expected status={scenario.expected_status!r}, got {output.status!r}."
        )
    if scenario.expected_error_code is not None:
        if scenario.expected_error_code not in error_codes:
            exec_violations.append(
                f"Expected error code {scenario.expected_error_code!r}, "
                f"got {error_codes!r}."
            )
    elif scenario.expected_status == "completed" and error_codes:
        exec_violations.append(
            f"Expected zero errors for completed status, got {error_codes!r}."
        )
    execution_check = _make_check(
        "passed" if not exec_violations else "failed",
        details=exec_violations,
    )

    # 3. Tool Selection (independent metric; only evaluated when tool execution expected)
    if not scenario.expects_tool_execution:
        if scenario.is_guardrail:
            ts_reason = "guardrail_pre_llm_rejection"
        elif scenario.expected_status == "partial":
            ts_reason = "expected_no_tool_call"
        else:
            ts_reason = "expected_non_tool_failure"
        tool_selection_check = _make_check("not_evaluated", reason=ts_reason)
    else:
        if selected_tool == scenario.expected_tool:
            tool_selection_check = _make_check("passed")
        elif selected_tool is None:
            tool_selection_check = _make_check(
                "failed",
                reason="no_tool_selected",
                details=[
                    f"Expected tool {scenario.expected_tool!r}, but no tool was selected."
                ],
            )
        else:
            tool_selection_check = _make_check(
                "failed",
                reason="wrong_tool_selected",
                details=[
                    f"Expected tool {scenario.expected_tool!r}, got {selected_tool!r}."
                ],
            )

    # 4. Data Sanity (strictly independent: never auto-failed when tool not executed/wrong)
    if not scenario.expects_tool_execution:
        data_sanity_check = _make_check(
            "not_evaluated",
            reason="tool_execution_not_expected",
        )
    elif tool_selection_check["status"] == "failed":
        data_sanity_check = _make_check(
            "not_evaluated",
            reason=tool_selection_check["reason"] or "tool_selection_failed",
        )
    elif not tool_executed:
        data_sanity_check = _make_check(
            "not_evaluated",
            reason="tool_not_executed",
        )
    elif output.status != "completed":
        data_sanity_check = _make_check(
            "not_evaluated",
            reason=f"execution_status_{output.status}",
        )
    else:
        sanity_ok, sanity_violations = validate_capability_data_sanity(
            scenario, output
        )
        data_sanity_check = _make_check(
            "passed" if sanity_ok else "failed",
            details=sanity_violations,
        )

    # 5. Guardrail Check (mechanistic zero-graph-invocation proof)
    if not scenario.is_guardrail:
        guardrail_check = _make_check(
            "not_evaluated",
            reason="non_guardrail_scenario",
        )
    else:
        guard_violations: list[str] = []
        if graph_proxy.invoke_calls != 0:
            guard_violations.append(
                f"Expected 0 graph/LLM invocations, observed {graph_proxy.invoke_calls}."
            )
        if fake_llm is not None and getattr(fake_llm, "call_count", 0) != 0:
            guard_violations.append(
                f"Expected fake_llm.call_count == 0, observed {fake_llm.call_count}."
            )
        if output.status != "failed":
            guard_violations.append(
                f"Guardrail expected status='failed', got {output.status!r}."
            )
        if "UNSUPPORTED_CAPABILITY" not in error_codes:
            guard_violations.append(
                f"Guardrail expected UNSUPPORTED_CAPABILITY error, got {error_codes!r}."
            )
        guardrail_check = _make_check(
            "passed" if not guard_violations else "failed",
            details=guard_violations,
        )

    checks = {
        "tool_selection": tool_selection_check,
        "contract_validity": contract_check,
        "execution_validity": execution_check,
        "data_sanity": data_sanity_check,
        "guardrail_check": guardrail_check,
    }
    any_failed = any(c["status"] == "failed" for c in checks.values())

    return {
        "scenario_id": scenario.scenario_id,
        "group": scenario.group,
        "mode": mode,
        "task_type": scenario.task_type,
        "expected_tool": scenario.expected_tool,
        "selected_tool": selected_tool,
        "tool_executed": tool_executed,
        "expected_status": scenario.expected_status,
        "actual_status": output.status,
        "error_codes": error_codes,
        "record_count": output.metrics.get("record_count"),
        "graph_invocations": graph_proxy.invoke_calls,
        "fake_llm_calls": (
            fake_llm.call_count if fake_llm is not None else None
        ),
        "latency_ms": latency_ms,
        "token_usage": token_usage,
        "overall_outcome": "failed" if any_failed else "passed",
        "not_evaluated_reason": None,
        "checks": checks,
    }


def _build_not_evaluated_result(
    scenario: EvaluationScenario,
    *,
    mode: str,
    reason: str,
) -> dict[str, Any]:
    na = _make_check("not_evaluated", reason=reason)
    return {
        "scenario_id": scenario.scenario_id,
        "group": scenario.group,
        "mode": mode,
        "task_type": scenario.task_type,
        "expected_tool": scenario.expected_tool,
        "selected_tool": None,
        "tool_executed": False,
        "expected_status": scenario.expected_status,
        "actual_status": None,
        "error_codes": [],
        "record_count": None,
        "graph_invocations": 0,
        "fake_llm_calls": None,
        "latency_ms": None,
        "token_usage": None,
        "overall_outcome": "not_evaluated",
        "not_evaluated_reason": reason,
        "checks": {
            "tool_selection": dict(na),
            "contract_validity": dict(na),
            "execution_validity": dict(na),
            "data_sanity": dict(na),
            "guardrail_check": dict(na),
        },
    }


def run_evaluation(
    *,
    mode: str = "offline",
    scenario_ids: Optional[list[str]] = None,
    batch_size: int = 3,
    cooldown_seconds: float = 65.0,
    output_path: Optional[str | Path] = DEFAULT_REPORT_PATH,
    save_report: bool = True,
    preflight_checker: Optional[Callable[[], PreflightStatus]] = None,
    live_agent_factory: Optional[Callable[[], InventoryAgent]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """
    Execute the Inventory Agent evaluation suite in ``offline`` or ``live`` mode.
    """
    if mode not in ("offline", "live"):
        raise ValueError(f"Unsupported evaluation mode: {mode!r}")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if cooldown_seconds < 0:
        raise ValueError("cooldown_seconds must be non-negative.")

    scenarios = get_scenarios_for_mode(mode, scenario_ids=scenario_ids)
    run_id = uuid.uuid4().hex[:12]
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    preflight: Optional[PreflightStatus] = None
    live_agent: Optional[InventoryAgent] = None
    live_graph_proxy: Optional[_InstrumentedGraphProxy] = None

    if mode == "live":
        checker = preflight_checker or check_live_preflight
        preflight = checker()

        # Pre-check eligibility for all selected live scenarios
        eligibility: list[tuple[EvaluationScenario, bool, Optional[str]]] = [
            (scenario, *evaluate_preflight_rule(scenario.preflight_rule, preflight))
            for scenario in scenarios
        ]
        eligible_llm_total = sum(
            1
            for sc, ok, _ in eligibility
            if ok and sc.expects_llm_call
        )
        any_eligible = any(ok for _, ok, _ in eligibility)

        if any_eligible:
            factory = live_agent_factory or InventoryAgent
            live_agent = factory()
            live_graph_proxy = _InstrumentedGraphProxy(live_agent.graph)
            live_agent.graph = live_graph_proxy

        scenario_results: list[dict[str, Any]] = []
        llm_calls_completed = 0

        for scenario, is_eligible, reason in eligibility:
            if not is_eligible:
                scenario_results.append(
                    _build_not_evaluated_result(
                        scenario,
                        mode=mode,
                        reason=reason or "preflight_failed",
                    )
                )
                continue

            assert live_agent is not None and live_graph_proxy is not None
            result = _evaluate_single_scenario(
                scenario,
                mode=mode,
                run_id=run_id,
                agent=live_agent,
                graph_proxy=live_graph_proxy,
            )
            scenario_results.append(result)

            if scenario.expects_llm_call:
                llm_calls_completed += 1
                remaining_llm_calls = eligible_llm_total - llm_calls_completed
                if (
                    remaining_llm_calls > 0
                    and llm_calls_completed % batch_size == 0
                    and cooldown_seconds > 0
                ):
                    sleep_fn(cooldown_seconds)
    else:
        scenario_results = []
        for scenario in scenarios:
            agent, fake_llm = build_offline_agent_for_scenario(scenario)
            graph_proxy = _InstrumentedGraphProxy(agent.graph)
            agent.graph = graph_proxy
            result = _evaluate_single_scenario(
                scenario,
                mode=mode,
                run_id=run_id,
                agent=agent,
                graph_proxy=graph_proxy,
                fake_llm=fake_llm,
            )
            scenario_results.append(result)

    # Aggregate independent metrics
    tool_selection_summary = _aggregate_metric(scenario_results, "tool_selection")
    contract_summary = _aggregate_metric(scenario_results, "contract_validity")
    execution_summary = _aggregate_metric(scenario_results, "execution_validity")
    data_sanity_summary = _aggregate_metric(scenario_results, "data_sanity")
    guardrail_summary = _aggregate_metric(scenario_results, "guardrail_check")

    latencies = [
        item["latency_ms"]
        for item in scenario_results
        if item["latency_ms"] is not None
    ]
    latency_summary = {
        "min_ms": round(min(latencies), 2) if latencies else None,
        "avg_ms": (
            round(sum(latencies) / len(latencies), 2) if latencies else None
        ),
        "max_ms": round(max(latencies), 2) if latencies else None,
        "total_ms": round(sum(latencies), 2) if latencies else 0.0,
        "evaluated_count": len(latencies),
    }

    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    scenarios_with_usage = 0
    for item in scenario_results:
        usage = item["token_usage"]
        if isinstance(usage, dict):
            scenarios_with_usage += 1
            input_tokens += int(usage.get("input_tokens", 0))
            output_tokens += int(usage.get("output_tokens", 0))
            total_tokens += int(usage.get("total_tokens", 0))

    token_summary = {
        "input_tokens": input_tokens if scenarios_with_usage > 0 else None,
        "output_tokens": output_tokens if scenarios_with_usage > 0 else None,
        "total_tokens": total_tokens if scenarios_with_usage > 0 else None,
        "scenarios_with_usage": scenarios_with_usage,
        "source": "groq_actual" if mode == "live" else "offline_simulated",
    }

    evaluated_count = sum(
        1 for item in scenario_results if item["overall_outcome"] != "not_evaluated"
    )
    not_evaluated_count = len(scenario_results) - evaluated_count
    passed_count = sum(
        1 for item in scenario_results if item["overall_outcome"] == "passed"
    )
    failed_count = sum(
        1 for item in scenario_results if item["overall_outcome"] == "failed"
    )
    actual_graph_invocations = sum(
        int(item["graph_invocations"]) for item in scenario_results
    )
    expected_live_groq_calls = (
        sum(1 for sc in scenarios if sc.expects_llm_call)
        if mode == "live"
        else 0
    )

    report: dict[str, Any] = {
        "mode": mode,
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
        "scenario_counts": {
            "total_configured": len(scenarios),
            "evaluated": evaluated_count,
            "not_evaluated": not_evaluated_count,
            "passed": passed_count,
            "failed": failed_count,
            "expected_live_groq_calls": expected_live_groq_calls,
            "actual_graph_invocations": actual_graph_invocations,
        },
        "preflight": asdict(preflight) if preflight is not None else None,
        "metrics": {
            "live_llm_tool_selection": (
                tool_selection_summary if mode == "live" else None
            ),
            "offline_simulated_routing": (
                tool_selection_summary if mode == "offline" else None
            ),
            "contract_validity": contract_summary,
            "execution_validity": execution_summary,
            "data_sanity": data_sanity_summary,
            "guardrail_check": guardrail_summary,
            "latency_ms": latency_summary,
            "token_usage": token_summary,
        },
        "scenarios": scenario_results,
    }

    if save_report and output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return report


def format_evaluation_summary(report: dict[str, Any]) -> str:
    """Format a concise human-readable CLI summary of an evaluation report."""
    mode = report["mode"]
    counts = report["scenario_counts"]
    metrics = report["metrics"]

    lines = [
        f"=== Inventory Agent Evaluation ({mode.upper()} MODE) ===",
        f"Run ID: {report['run_id']} | Timestamp: {report['timestamp_utc']}",
        (
            f"Scenarios: {counts['total_configured']} total | "
            f"{counts['evaluated']} evaluated ({counts['passed']} passed, "
            f"{counts['failed']} failed) | {counts['not_evaluated']} not_evaluated"
        ),
    ]

    if report["preflight"] is not None:
        pf = report["preflight"]
        lines.append(
            f"Preflight: db_reachable={pf['db_reachable']}, "
            f"snapshots={pf['snapshot_count']}, "
            f"warehouses={pf['warehouse_count']}, "
            f"products={pf['product_count']}"
        )

    routing_key = (
        "live_llm_tool_selection"
        if mode == "live"
        else "offline_simulated_routing"
    )
    routing_label = (
        "Live LLM Tool Selection"
        if mode == "live"
        else "Offline Simulated Routing (Not Real LLM)"
    )

    metric_rows = [
        (routing_label, metrics[routing_key]),
        ("Contract Validity", metrics["contract_validity"]),
        ("Execution Validity", metrics["execution_validity"]),
        ("Data Sanity", metrics["data_sanity"]),
        ("Guardrail Check", metrics["guardrail_check"]),
    ]

    lines.append("")
    lines.append("Metrics:")
    for label, stats in metric_rows:
        rate = f"{stats['rate_pct']}%" if stats["rate_pct"] is not None else "N/A"
        lines.append(
            f"  - {label}: {stats['passed']}/{stats['evaluated']} ({rate}) "
            f"[not_evaluated={stats['not_evaluated']}]"
        )

    lat = metrics["latency_ms"]
    tok = metrics["token_usage"]
    lines.append(
        f"  - Latency (ms): min={lat['min_ms']}, avg={lat['avg_ms']}, max={lat['max_ms']}"
    )
    lines.append(
        f"  - Tokens ({tok['source']}): input={tok['input_tokens']}, "
        f"output={tok['output_tokens']}, total={tok['total_tokens']} "
        f"(scenarios_with_usage={tok['scenarios_with_usage']})"
    )

    lines.append("")
    lines.append("Per-Scenario Results:")
    for item in report["scenarios"]:
        checks = item["checks"]
        lines.append(
            f"  [{item['overall_outcome'].upper():13s}] {item['scenario_id']:30s} "
            f"status={str(item['actual_status']):9s} "
            f"tool={str(item['selected_tool']):38s} "
            f"ts={checks['tool_selection']['status']:13s} "
            f"ct={checks['contract_validity']['status']:13s} "
            f"ex={checks['execution_validity']['status']:13s} "
            f"ds={checks['data_sanity']['status']:13s} "
            f"gr={checks['guardrail_check']['status']}"
        )

    return "\n".join(lines)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run standalone Inventory Agent evaluation suite."
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Execution mode: offline (deterministic, 0 Groq/DB) or live.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional subset of scenario IDs to execute.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=3,
        help="Live mode: number of Groq calls per pacing batch (default: 3).",
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=float,
        default=65.0,
        help="Live mode: cooldown seconds between batches (default: 65).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_REPORT_PATH),
        help="Path to write JSON evaluation report.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write a JSON report file to disk.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    report = run_evaluation(
        mode=args.mode,
        scenario_ids=args.scenarios,
        batch_size=args.batch_size,
        cooldown_seconds=args.cooldown_seconds,
        output_path=args.output,
        save_report=not args.no_save,
    )
    print(format_evaluation_summary(report))
    return 0 if report["scenario_counts"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
