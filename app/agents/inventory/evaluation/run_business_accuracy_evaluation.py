"""
Phase 2 Business Accuracy Evaluation — Layer B: Execution Runner & Reporter.

Executes all 27 controlled executions across all 24 parent scenarios (113
unique subcases) through the REAL standalone Inventory Agent pipeline:

    AgentInput -> InventoryAgent.run() -> build_inventory_graph() ->
    DeterministicToolRouterLLM -> ToolNode -> real Tool -> real Service ->
    Controlled In-Memory Repository -> AgentOutput

Zero PostgreSQL connections, zero production Repository instantiations, and
zero Groq API calls or environment credentials are required.

IMPORTANT: Do not import ``unittest`` in this module because
``app.agents.inventory.config.logging.is_logging_enabled()`` disables JSONL
logging when ``unittest`` is loaded in ``sys.modules``.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import date, datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Optional
import uuid

from langchain_core.messages import AIMessage

from app.agents.inventory.agent import InventoryAgent
from app.agents.inventory.graph import build_inventory_graph
from app.agents.inventory.services.inventory_risk_service import (
    InventoryRiskService,
)
from app.agents.inventory.services.inventory_turnover_service import (
    InventoryTurnoverService,
)
from app.agents.inventory.services.overstock_detection_service import (
    OverstockDetectionService,
)
from app.agents.inventory.services.reorder_point_service import (
    ReorderPointService,
)
from app.agents.inventory.services.replenishment_requirement_service import (
    ReplenishmentRequirementService,
)
from app.agents.inventory.services.stock_level_service import StockLevelService
from app.agents.inventory.services.stockout_detection_service import (
    StockoutDetectionService,
)
from app.agents.inventory.services.warehouse_capacity_service import (
    WarehouseCapacityService,
)
from app.agents.inventory.tools.inventory_risk_tools import (
    create_inventory_risk_assessment_tool,
)
from app.agents.inventory.tools.inventory_turnover_tools import (
    create_inventory_turnover_analysis_tool,
)
from app.agents.inventory.tools.overstock_detection_tools import (
    create_overstock_detection_tool,
)
from app.agents.inventory.tools.reorder_point_tools import (
    create_reorder_point_monitoring_tool,
)
from app.agents.inventory.tools.replenishment_requirement_tools import (
    create_replenishment_requirement_analysis_tool,
)
from app.agents.inventory.tools.stock_level_tools import (
    create_stock_level_monitoring_tool,
)
from app.agents.inventory.tools.stockout_detection_tools import (
    create_stockout_detection_tool,
)
from app.agents.inventory.tools.warehouse_capacity_tools import (
    create_warehouse_capacity_analysis_tool,
)
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentOutput
from app.agents.inventory.evaluation.business_accuracy_scenarios import (
    BusinessAccuracyExecution,
    get_all_executions,
)
from app.agents.inventory.evaluation.business_accuracy_validators import (
    OUTER_AGENT_OUTPUT_ENVELOPE_FIELDS,
    validate_execution_result,
)


DEFAULT_BUSINESS_ACCURACY_REPORT_PATH = (
    Path(__file__).resolve().parent.parent
    / "logs"
    / "business_accuracy_report.json"
)


# ---------------------------------------------------------------------------
# Controlled In-Memory Repository (Zero PostgreSQL, Zero Production Repo)
# ---------------------------------------------------------------------------

class ControlledInMemoryRepository:
    """
    Pure in-memory repository adapter serving static fixture data to all 8
    production Inventory Services without instantiating any production
    repository or touching ``get_db_engine``.
    """

    def __init__(self, fixtures: dict[str, Any]):
        self._fixtures = deepcopy(fixtures)

    def get_latest_snapshots(self) -> list[dict[str, Any]]:
        return deepcopy(self._fixtures.get("latest_snapshots", []))

    def get_daily_snapshots(
        self,
        start_date: date,
        end_date: date,
    ) -> list[dict[str, Any]]:
        return [
            deepcopy(row)
            for row in self._fixtures.get("daily_snapshots", [])
            if start_date <= row["snapshot_date"] <= end_date
        ]

    def get_replenishment_policies(self) -> list[dict[str, Any]]:
        return deepcopy(self._fixtures.get("replenishment_policies", []))

    def get_sales_history(
        self,
        start_date: date,
        end_date: date,
    ) -> list[dict[str, Any]]:
        return [
            deepcopy(row)
            for row in self._fixtures.get("sales_history", [])
            if start_date <= row["movement_day"] <= end_date
        ]

    def get_open_incoming_shipments(
        self,
        as_of_date: date,
    ) -> list[dict[str, Any]]:
        return [
            deepcopy(row)
            for row in self._fixtures.get("open_incoming_shipments", [])
            if row.get("expected_arrival_date") is not None
            and row["expected_arrival_date"] >= as_of_date
            and str(row.get("status", "")).strip().lower()
            in ("pending", "in_transit")
            and row["ordered_quantity"] > (row.get("received_quantity") or 0)
        ]

    def get_historical_lead_times(self) -> list[dict[str, Any]]:
        return deepcopy(self._fixtures.get("historical_lead_times", []))

    def get_snapshot_coverage_counts(
        self,
        analysis_period_days: int,
    ) -> list[dict[str, Any]]:
        return deepcopy(self._fixtures.get("snapshot_coverage_counts", []))

    def get_historical_po_supplier_stats(self) -> list[dict[str, Any]]:
        return deepcopy(
            self._fixtures.get("historical_po_supplier_stats", [])
        )

    def get_warehouse_capacity_usage(self) -> list[dict[str, Any]]:
        return deepcopy(self._fixtures.get("warehouse_capacity_usage", []))

    def get_product_active_flags(self) -> list[dict[str, Any]]:
        return deepcopy(self._fixtures.get("product_active_flags", []))

    def get_warehouses(self) -> list[dict[str, Any]]:
        return deepcopy(self._fixtures.get("warehouses", []))

    def get_products_catalog(self) -> list[dict[str, Any]]:
        return deepcopy(self._fixtures.get("products_catalog", []))

    def get_latest_unit_costs(self) -> list[dict[str, Any]]:
        return deepcopy(self._fixtures.get("latest_unit_costs", []))

    def get_product_latest_unit_costs(self) -> list[dict[str, Any]]:
        return deepcopy(self._fixtures.get("product_latest_unit_costs", []))


# ---------------------------------------------------------------------------
# Deterministic Tool Router LLM (Isolates Business Logic from Live Groq)
# ---------------------------------------------------------------------------

class DeterministicToolRouterLLM:
    """
    Deterministic fake chat model returning a single tool call matching the
    execution's expected tool and parameters so LangGraph executes the real
    ToolNode -> real Tool -> real Service pipeline with zero Groq calls.
    """

    def __init__(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        call_id: str,
    ):
        self.tool_name = tool_name
        self.tool_args = dict(tool_args)
        self.call_id = call_id
        self.bound_tools: list[Any] = []
        self.call_count: int = 0

    def bind_tools(self, tools: list[Any]) -> "DeterministicToolRouterLLM":
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.call_count += 1
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": self.tool_name,
                    "args": dict(self.tool_args),
                    "id": self.call_id,
                    "type": "tool_call",
                }
            ],
        )


def _build_service_and_tool(
    execution: BusinessAccuracyExecution,
    *,
    service_wrapper: Optional[Callable[[str, Any], Any]] = None,
) -> tuple[Any, Any]:
    """Instantiate the real production Service + real Tool for an execution."""
    repo = ControlledInMemoryRepository(execution.repository_fixtures)
    cap = execution.capability

    if cap == "stock_level_monitoring":
        service: Any = StockLevelService(repository=repo)
        if service_wrapper is not None:
            service = service_wrapper(cap, service)
        tool = create_stock_level_monitoring_tool(service=service)
    elif cap == "stockout_detection":
        service = StockoutDetectionService(repository=repo)
        if service_wrapper is not None:
            service = service_wrapper(cap, service)
        tool = create_stockout_detection_tool(service=service)
    elif cap == "overstock_detection":
        service = OverstockDetectionService(repository=repo)
        if service_wrapper is not None:
            service = service_wrapper(cap, service)
        tool = create_overstock_detection_tool(service=service)
    elif cap == "inventory_turnover_analysis":
        service = InventoryTurnoverService(repository=repo)
        if service_wrapper is not None:
            service = service_wrapper(cap, service)
        tool = create_inventory_turnover_analysis_tool(service=service)
    elif cap == "reorder_point_monitoring":
        service = ReorderPointService(repository=repo)
        if service_wrapper is not None:
            service = service_wrapper(cap, service)
        tool = create_reorder_point_monitoring_tool(service=service)
    elif cap == "inventory_risk_assessment":
        service = InventoryRiskService(repository=repo)
        if service_wrapper is not None:
            service = service_wrapper(cap, service)
        tool = create_inventory_risk_assessment_tool(service=service)
    elif cap == "warehouse_capacity_analysis":
        service = WarehouseCapacityService(repository=repo)
        if service_wrapper is not None:
            service = service_wrapper(cap, service)
        tool = create_warehouse_capacity_analysis_tool(service=service)
    elif cap == "replenishment_requirement_analysis":
        service = ReplenishmentRequirementService(repository=repo)
        if service_wrapper is not None:
            service = service_wrapper(cap, service)
        tool = create_replenishment_requirement_analysis_tool(service=service)
    else:
        raise ValueError(f"Unsupported capability: {cap!r}")

    return service, tool


def _rate_pct(numerator: int, denominator: int) -> Optional[float]:
    if denominator <= 0:
        return None
    return round((numerator / denominator) * 100.0, 2)


def _aggregate_field_metrics(
    execution_results: list[dict[str, Any]],
    *,
    contract_option: Optional[str] = None,
) -> dict[str, Any]:
    primary_records = 0
    summary_records = 0
    exact_total = 0
    exact_matched = 0
    schema_only_total = 0
    schema_only_passed = 0

    for item in execution_results:
        if contract_option is not None and item["contract_option"] != contract_option:
            continue
        counts = item["payload_field_counts"]
        primary_records += counts["primary_records_count"]
        summary_records += counts["summary_records_count"]
        comb = counts["combined"]
        exact_total += comb["exact_total"]
        exact_matched += comb["exact_matched"]
        schema_only_total += comb["schema_only_total"]
        schema_only_passed += comb["schema_only_passed"]

    total_leaf = exact_total + schema_only_total
    return {
        "scope": "capability_data_payload_only",
        "excludes_outer_agent_output_envelope": True,
        "primary_records_count": primary_records,
        "summary_records_count": summary_records,
        "total_expected_leaf_fields": total_leaf,
        "exact_value_leaf_fields": exact_total,
        "matched_exact_value_leaf_fields": exact_matched,
        "schema_only_leaf_fields": schema_only_total,
        "passed_schema_only_leaf_fields": schema_only_passed,
        "unclassified_leaf_fields": 0,
        "exact_value_accuracy_rate": _rate_pct(exact_matched, exact_total),
        "schema_compliance_rate": _rate_pct(
            schema_only_passed, schema_only_total
        ),
        "field_validation_coverage": {
            "defined_validation_coverage_pct": _rate_pct(
                exact_total + schema_only_total, total_leaf
            ),
            "exact_value_validation_coverage_pct": _rate_pct(
                exact_total, total_leaf
            ),
            "schema_only_validation_coverage_pct": _rate_pct(
                schema_only_total, total_leaf
            ),
        },
    }


def _rollup_parent_scenarios(
    execution_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for item in execution_results:
        pid = item["parent_scenario_id"]
        if pid not in grouped:
            grouped[pid] = []
            order.append(pid)
        grouped[pid].append(item)

    dim_names = (
        "data_accuracy",
        "business_rule_compliance",
        "risk_assessment_accuracy",
        "recommendation_validity",
        "business_decision_consistency",
    )

    parent_results: list[dict[str, Any]] = []
    for pid in order:
        children = grouped[pid]
        outcomes = [c["outcome"] for c in children]
        if any(o == "execution_failure" for o in outcomes):
            parent_outcome = "execution_failure"
            parent_dims = {
                dn: {"status": "not_evaluated", "reason": "execution_failure"}
                for dn in dim_names
            }
        elif all(o == "business_pass" for o in outcomes):
            parent_outcome = "business_pass"
            parent_dims = {}
            for dn in dim_names:
                statuses = [c["dimensions"][dn]["status"] for c in children]
                if any(s == "failed" for s in statuses):
                    parent_dims[dn] = {"status": "failed"}
                elif any(s == "passed" for s in statuses):
                    parent_dims[dn] = {"status": "passed"}
                else:
                    parent_dims[dn] = {"status": "not_evaluated"}
        elif any(o == "business_fail" for o in outcomes):
            parent_outcome = "business_fail"
            parent_dims = {}
            for dn in dim_names:
                statuses = [c["dimensions"][dn]["status"] for c in children]
                if any(s == "failed" for s in statuses):
                    parent_dims[dn] = {"status": "failed"}
                elif any(s == "passed" for s in statuses):
                    parent_dims[dn] = {"status": "passed"}
                else:
                    parent_dims[dn] = {"status": "not_evaluated"}
        else:
            parent_outcome = "not_evaluated"
            parent_dims = {
                dn: {"status": "not_evaluated"} for dn in dim_names
            }

        parent_results.append({
            "parent_scenario_id": pid,
            "capability": children[0]["capability"],
            "contract_option": children[0]["contract_option"],
            "execution_ids": [c["execution_id"] for c in children],
            "outcome": parent_outcome,
            "dimensions": parent_dims,
            "subcase_count": sum(len(c["subcases"]) for c in children),
        })

    return parent_results


def run_business_accuracy_evaluation(
    *,
    scenario_ids: Optional[list[str]] = None,
    output_path: Optional[str | Path] = DEFAULT_BUSINESS_ACCURACY_REPORT_PATH,
    save_report: bool = True,
    service_wrapper: Optional[Callable[[str, Any], Any]] = None,
    output_mutator: Optional[
        Callable[[BusinessAccuracyExecution, AgentOutput], Any]
    ] = None,
    run_id: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute the Phase 2 Business Accuracy Evaluation suite and return the
    complete structured JSON report.
    """
    all_executions = get_all_executions()
    if scenario_ids is not None:
        wanted = set(scenario_ids)
        executions = [
            ex
            for ex in all_executions
            if ex.parent_scenario_id in wanted or ex.execution_id in wanted
        ]
        if not executions:
            raise ValueError(
                f"No executions matched scenario_ids={scenario_ids!r}."
            )
    else:
        executions = all_executions

    resolved_run_id = run_id or uuid.uuid4().hex[:12]
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    execution_results: list[dict[str, Any]] = []
    all_subcase_results: list[dict[str, Any]] = []

    for execution in executions:
        request_id = f"ba-req-{resolved_run_id}-{execution.execution_id}"
        task_id = f"ba-task-{execution.execution_id}"

        agent_input = AgentInput(
            request_id=request_id,
            task_id=task_id,
            agent_name="inventory_agent",
            task_type=execution.capability,
            task_description=execution.task_description,
            user_request=execution.task_description,
            objective=(
                f"Evaluate business accuracy for {execution.capability} "
                f"({execution.execution_id})."
            ),
            context={"tool_args": dict(execution.tool_args)},
        )

        _, tool = _build_service_and_tool(
            execution, service_wrapper=service_wrapper
        )
        router_llm = DeterministicToolRouterLLM(
            tool_name=execution.expected_tool,
            tool_args=execution.tool_args,
            call_id=f"call_{execution.execution_id}",
        )
        graph = build_inventory_graph(llm=router_llm, tools=[tool])
        agent = InventoryAgent(graph=graph)

        actual_output = agent.run(agent_input)
        if output_mutator is not None:
            actual_output = output_mutator(execution, actual_output)

        val_res = validate_execution_result(
            execution,
            actual_output,
            expected_request_id=request_id,
            expected_task_id=task_id,
        )
        val_res["router_llm_calls"] = router_llm.call_count
        execution_results.append(val_res)
        all_subcase_results.extend(val_res["subcases"])

    # Roll up 24 parent scenarios from 27 executions
    parent_results = _rollup_parent_scenarios(execution_results)

    # Tier 1: Scenario-Level Metrics
    total_scenarios = len(parent_results)
    business_pass_scenarios = sum(
        1 for p in parent_results if p["outcome"] == "business_pass"
    )
    business_fail_scenarios = sum(
        1 for p in parent_results if p["outcome"] == "business_fail"
    )
    execution_failure_scenarios = sum(
        1 for p in parent_results if p["outcome"] == "execution_failure"
    )
    not_evaluated_scenarios = sum(
        1 for p in parent_results if p["outcome"] == "not_evaluated"
    )

    scenario_tier = {
        "total_scenarios": total_scenarios,
        "total_executions": len(execution_results),
        "business_pass_scenarios": business_pass_scenarios,
        "business_fail_scenarios": business_fail_scenarios,
        "execution_failure_scenarios": execution_failure_scenarios,
        "not_evaluated_scenarios": not_evaluated_scenarios,
        "business_evaluation_pass_rate": _rate_pct(
            business_pass_scenarios,
            business_pass_scenarios + business_fail_scenarios,
        ),
    }

    # Tier 2: Dimension-Level Metrics (24 parent scenarios x 5 = 120 slots)
    dim_map = {
        "data_accuracy": "data_accuracy_rate",
        "business_rule_compliance": "business_rule_compliance_rate",
        "risk_assessment_accuracy": "risk_classification_accuracy",
        "recommendation_validity": "recommendation_validity_rate",
        "business_decision_consistency": "business_decision_consistency_rate",
    }
    passed_dims_total = 0
    failed_dims_total = 0
    not_eval_dims_total = 0
    per_dimension: dict[str, dict[str, Any]] = {}

    for dim_key, rate_name in dim_map.items():
        dp = sum(
            1 for p in parent_results if p["dimensions"][dim_key]["status"] == "passed"
        )
        df = sum(
            1 for p in parent_results if p["dimensions"][dim_key]["status"] == "failed"
        )
        dn = sum(
            1
            for p in parent_results
            if p["dimensions"][dim_key]["status"] == "not_evaluated"
        )
        passed_dims_total += dp
        failed_dims_total += df
        not_eval_dims_total += dn
        per_dimension[dim_key] = {
            "rate_name": rate_name,
            "passed": dp,
            "failed": df,
            "evaluated": dp + df,
            "not_evaluated": dn,
            "rate_pct": _rate_pct(dp, dp + df),
        }

    dimension_tier = {
        "total_dimension_slots": (
            passed_dims_total + failed_dims_total + not_eval_dims_total
        ),
        "passed_dimensions": passed_dims_total,
        "failed_dimensions": failed_dims_total,
        "not_evaluated_dimensions": not_eval_dims_total,
        "business_accuracy_rate": _rate_pct(
            passed_dims_total, passed_dims_total + failed_dims_total
        ),
        "data_accuracy_rate": per_dimension["data_accuracy"]["rate_pct"],
        "business_rule_compliance_rate": per_dimension[
            "business_rule_compliance"
        ]["rate_pct"],
        "risk_classification_accuracy": per_dimension[
            "risk_assessment_accuracy"
        ]["rate_pct"],
        "recommendation_validity_rate": per_dimension[
            "recommendation_validity"
        ]["rate_pct"],
        "business_decision_consistency_rate": per_dimension[
            "business_decision_consistency"
        ]["rate_pct"],
        "per_dimension": per_dimension,
    }

    # Tier 3: Subcase-Level Metrics (113 unique subcases)
    passed_subcases = sum(
        1 for s in all_subcase_results if s["outcome"] == "business_pass"
    )
    failed_subcases = sum(
        1 for s in all_subcase_results if s["outcome"] == "business_fail"
    )
    exec_fail_subcases = sum(
        1
        for s in all_subcase_results
        if s["outcome"] == "not_evaluated"
        and s.get("reason") == "execution_failure"
    )
    not_eval_subcases = sum(
        1 for s in all_subcase_results if s["outcome"] == "not_evaluated"
    )

    per_capability_subcases: dict[str, dict[str, Any]] = {}
    for s in all_subcase_results:
        cap = s["capability"]
        bucket = per_capability_subcases.setdefault(
            cap,
            {
                "total": 0,
                "passed": 0,
                "failed": 0,
                "not_evaluated": 0,
                "execution_failure": 0,
            },
        )
        bucket["total"] += 1
        if s["outcome"] == "business_pass":
            bucket["passed"] += 1
        elif s["outcome"] == "business_fail":
            bucket["failed"] += 1
        else:
            bucket["not_evaluated"] += 1
            if s.get("reason") == "execution_failure":
                bucket["execution_failure"] += 1
    for bucket in per_capability_subcases.values():
        bucket["subcase_accuracy_rate"] = _rate_pct(
            bucket["passed"], bucket["passed"] + bucket["failed"]
        )

    subcase_tier = {
        "total_subcases": len(all_subcase_results),
        "passed_subcases": passed_subcases,
        "failed_subcases": failed_subcases,
        "not_evaluated_subcases": not_eval_subcases,
        "execution_failure_subcases": exec_fail_subcases,
        "subcase_accuracy_rate": _rate_pct(
            passed_subcases, passed_subcases + failed_subcases
        ),
        "per_capability": per_capability_subcases,
    }

    # Tier 4: Execution Failure Metrics
    execution_failure_tier = {
        "execution_failure_scenarios": execution_failure_scenarios,
        "execution_failure_subcases": exec_fail_subcases,
        "execution_failure_rate": _rate_pct(
            execution_failure_scenarios, total_scenarios
        ),
    }

    # Supporting Field-Level Metrics (Capability `data` Payload ONLY)
    option_a_field_metrics = _aggregate_field_metrics(
        execution_results, contract_option="option_a"
    )
    option_b_field_metrics = _aggregate_field_metrics(
        execution_results, contract_option="option_b"
    )
    combined_field_metrics = _aggregate_field_metrics(
        execution_results, contract_option=None
    )

    # Separate Outer AgentOutput Contract Validity Dimension
    outer_passed = sum(
        1
        for ex in execution_results
        if ex["outer_contract_validity"]["status"] == "passed"
    )
    outer_failed = sum(
        1
        for ex in execution_results
        if ex["outer_contract_validity"]["status"] == "failed"
    )
    outer_contract_validity = {
        "scope": "outer_agent_output_envelope_only",
        "envelope_fields": list(OUTER_AGENT_OUTPUT_ENVELOPE_FIELDS),
        "excluded_from_payload_leaf_counts": True,
        "passed": outer_passed,
        "failed": outer_failed,
        "evaluated": outer_passed + outer_failed,
        "rate_pct": _rate_pct(outer_passed, outer_passed + outer_failed),
    }

    report: dict[str, Any] = {
        "evaluation_phase": "phase_2_business_accuracy",
        "design_revision": "Revision 9",
        "run_id": resolved_run_id,
        "timestamp_utc": timestamp_utc,
        "metrics": {
            "scenario_level": scenario_tier,
            "dimension_level": dimension_tier,
            "subcase_level": subcase_tier,
            "execution_failure": execution_failure_tier,
            "field_level_capability_payload": {
                "option_a": option_a_field_metrics,
                "option_b": option_b_field_metrics,
                "combined": combined_field_metrics,
            },
            "outer_agent_output_contract_validity": outer_contract_validity,
        },
        "parent_scenarios": parent_results,
        "executions": execution_results,
    }

    if save_report and output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return report


def format_business_accuracy_summary(report: dict[str, Any]) -> str:
    m = report["metrics"]
    sc = m["scenario_level"]
    dm = m["dimension_level"]
    sb = m["subcase_level"]
    ef = m["execution_failure"]
    fa = m["field_level_capability_payload"]["option_a"]
    fb = m["field_level_capability_payload"]["option_b"]
    oc = m["outer_agent_output_contract_validity"]

    lines = [
        "=== Inventory Agent — Phase 2 Business Accuracy Evaluation ===",
        f"Run ID: {report['run_id']} | Design: {report['design_revision']}",
        (
            f"Parent Scenarios: {sc['total_scenarios']} total "
            f"({sc['total_executions']} executions) | "
            f"pass={sc['business_pass_scenarios']}, "
            f"fail={sc['business_fail_scenarios']}, "
            f"exec_fail={sc['execution_failure_scenarios']} | "
            f"pass_rate={sc['business_evaluation_pass_rate']}%"
        ),
        (
            f"Dimensions: {dm['passed_dimensions']}/"
            f"{dm['passed_dimensions'] + dm['failed_dimensions']} "
            f"({dm['business_accuracy_rate']}%) "
            f"[not_evaluated={dm['not_evaluated_dimensions']}]"
        ),
        (
            f"  data_accuracy={dm['data_accuracy_rate']}% | "
            f"business_rule_compliance={dm['business_rule_compliance_rate']}% | "
            f"risk_classification={dm['risk_classification_accuracy']}% | "
            f"recommendation_validity={dm['recommendation_validity_rate']}% | "
            f"consistency={dm['business_decision_consistency_rate']}%"
        ),
        (
            f"Subcases: {sb['passed_subcases']}/{sb['total_subcases']} "
            f"({sb['subcase_accuracy_rate']}%) "
            f"[failed={sb['failed_subcases']}, "
            f"exec_fail={sb['execution_failure_subcases']}]"
        ),
        (
            f"Capability Payload Leaf Fields — Option A: "
            f"{fa['matched_exact_value_leaf_fields']}/{fa['exact_value_leaf_fields']} "
            f"exact ({fa['exact_value_accuracy_rate']}%, cov="
            f"{fa['field_validation_coverage']['exact_value_validation_coverage_pct']}%)"
        ),
        (
            f"Capability Payload Leaf Fields — Option B: "
            f"{fb['matched_exact_value_leaf_fields']}/{fb['exact_value_leaf_fields']} "
            f"exact ({fb['exact_value_accuracy_rate']}%, cov="
            f"{fb['field_validation_coverage']['exact_value_validation_coverage_pct']}%) | "
            f"{fb['passed_schema_only_leaf_fields']}/{fb['schema_only_leaf_fields']} "
            f"schema-only ({fb['schema_compliance_rate']}%, cov="
            f"{fb['field_validation_coverage']['schema_only_validation_coverage_pct']}%) | "
            f"total={fb['total_expected_leaf_fields']}"
        ),
        (
            f"Outer AgentOutput Contract Validity (11 envelope fields, excluded "
            f"from payload leaf totals): {oc['passed']}/{oc['evaluated']} "
            f"({oc['rate_pct']}%)"
        ),
        f"Execution Failure Rate: {ef['execution_failure_rate']}%",
    ]
    return "\n".join(lines)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run standalone Inventory Agent Phase 2 Business Accuracy Evaluation."
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional parent scenario IDs or execution IDs to run.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_BUSINESS_ACCURACY_REPORT_PATH),
        help="Path to write JSON business accuracy report.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write a JSON report file to disk.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    report = run_business_accuracy_evaluation(
        scenario_ids=args.scenarios,
        output_path=args.output,
        save_report=not args.no_save,
    )
    print(format_business_accuracy_summary(report))
    sc = report["metrics"]["scenario_level"]
    return (
        0
        if sc["business_fail_scenarios"] == 0
        and sc["execution_failure_scenarios"] == 0
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
