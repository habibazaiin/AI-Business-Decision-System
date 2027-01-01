"""
Phase 3 Evaluation — Part 2: Robustness to Input Variations &
Consistency Across Repeated Runs.

Evaluates:
1. Robustness to Input Variations (10 scenarios):
   - Formal Arabic (MSA), Egyptian colloquial Arabic, terse English,
     typos & noisy prompts, Arabizi/mixed-language requests, explicit
     parameter extraction (analysis_period_days, max_days_of_supply,
     default_lead_time_days, minimum_confidence), tricky disambiguation,
     and an Arabic unsupported-capability pre-LLM guardrail (0 LLM calls).
2. Consistency Across Repeated Runs (3 representative scenarios x N repeats,
   default N=3):
   - Measures tool-selection agreement, extracted tool-arguments agreement,
     execution-status agreement, and full output consistency across repeats.

Supports two strictly separated execution modes:
- ``--mode offline``: Deterministic fake LLM (0 Groq calls, 0 DB) to validate
  the evaluation pipeline, contract checks, parameter matching, guardrail
  proof, and consistency scoring. Explicitly marks routing as simulated.
- ``--mode live``: Real Groq LLM (``get_llm()``) through the real
  ``InventoryAgent -> build_inventory_graph() -> ToolNode -> real Tools ->
  real Services`` pipeline backed by deterministic in-memory fixtures (so
  repeated runs isolate genuine LLM determinism without database drift), with
  controlled batch pacing.

IMPORTANT: Do not import ``unittest`` in this module.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Callable, Optional
import uuid

from langchain_core.messages import AIMessage

from app.agents.inventory.agent import InventoryAgent
from app.agents.inventory.config.llm import get_llm
from app.agents.inventory.config.logging import (
    extract_token_usage,
    extract_tool_call_details,
)
from app.agents.inventory.evaluation.business_accuracy_validators import (
    validate_outer_agent_output_contract,
)
from app.agents.inventory.evaluation.run_business_accuracy_evaluation import (
    ControlledInMemoryRepository,
)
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


DEFAULT_ROBUSTNESS_REPORT_PATH = (
    Path(__file__).resolve().parent.parent
    / "logs"
    / "robustness_consistency_report.json"
)


@dataclass(frozen=True)
class InputVariationScenario:
    """One robustness or consistency evaluation scenario."""

    scenario_id: str
    category: str
    task_type: str
    task_description: str
    user_request: str
    objective: str
    expected_tool: Optional[str]
    expected_status: str = "completed"
    expected_error_code: Optional[str] = None
    expected_tool_args: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    is_guardrail: bool = False

    def to_agent_input(self, *, run_id: str, suffix: str = "") -> AgentInput:
        tag = f"{self.scenario_id}{suffix}"
        return AgentInput(
            request_id=f"rob-req-{run_id}-{tag}",
            task_id=f"rob-task-{tag}",
            agent_name="inventory_agent",
            task_type=self.task_type,
            task_description=self.task_description,
            user_request=self.user_request,
            objective=self.objective,
            context=dict(self.context),
        )


ROBUSTNESS_SCENARIOS: tuple[InputVariationScenario, ...] = (
    InputVariationScenario(
        scenario_id="VAR_01_ARABIC_MSA_STOCK",
        category="arabic_msa",
        task_type="stock_level_monitoring",
        task_description="مراقبة مستويات المخزون الحالية لجميع المنتجات والمستودعات.",
        user_request="اعرض لي مستويات المخزون الحالية والكميات المتاحة والمحجوزة في جميع المخازن.",
        objective="Retrieve latest stock levels across all warehouses.",
        expected_tool="stock_level_monitoring_tool",
    ),
    InputVariationScenario(
        scenario_id="VAR_02_EGYPTIAN_ARABIC_STOCKOUT_PARAM",
        category="egyptian_colloquial_param_extraction",
        task_type="stockout_detection",
        task_description="اكتشاف نفاذ المخزون باستخدام فترة تحليل 45 يوم.",
        user_request="شوفلي المنتجات اللي قربت تخلص أو خلصت من المخزن بناءً على مبيعات آخر 45 يوم.",
        objective="Detect current and imminent stockouts over a 45-day window.",
        expected_tool="stockout_detection_tool",
        expected_tool_args={"analysis_period_days": 45},
    ),
    InputVariationScenario(
        scenario_id="VAR_03_TERSE_ENGLISH_OVERSTOCK_PARAMS",
        category="terse_english_multi_param",
        task_type="overstock_detection",
        task_description="overstock check; analysis_period_days=60, max_days_of_supply=90",
        user_request="overstock check 60d window max dos 90",
        objective="Identify overstocked SKUs using 60-day demand and 90-day max DOS.",
        expected_tool="overstock_detection_tool",
        expected_tool_args={
            "analysis_period_days": 60,
            "max_days_of_supply": 90,
        },
    ),
    InputVariationScenario(
        scenario_id="VAR_04_TYPOS_NOISY_TURNOVER",
        category="typos_and_noise",
        task_type="inventory_turnover_analysis",
        task_description="Analyze unit-based invntory trnover ratios and DIO over 30 days.",
        user_request=(
            "hey team btw ignore the marketing email from yesterday, pls check "
            "invntory trnover rat and slow moving skus for the last 30 dayz thx!"
        ),
        objective="Compute inventory turnover ratio and DIO despite noisy input.",
        expected_tool="inventory_turnover_analysis_tool",
    ),
    InputVariationScenario(
        scenario_id="VAR_05_PARAM_EXTRACTION_REORDER",
        category="explicit_param_extraction",
        task_type="reorder_point_monitoring",
        task_description="Monitor demand-based reorder points with default_lead_time_days=7.",
        user_request=(
            "Check which products hit their reorder point using a 30-day demand "
            "window and a fallback default lead time of 7 days."
        ),
        objective="Monitor reorder points with caller default lead time of 7 days.",
        expected_tool="reorder_point_monitoring_tool",
        expected_tool_args={"default_lead_time_days": 7.0},
    ),
    InputVariationScenario(
        scenario_id="VAR_06_ARABIC_RISK_CONFIDENCE_PARAM",
        category="arabic_param_extraction",
        task_type="inventory_risk_assessment",
        task_description="تقييم مخاطر المخزون بحد أدنى للثقة minimum_confidence=0.6.",
        user_request="اعمل تقييم شامل لمخاطر المخزون لكل منتج وخلي الحد الأدنى لثقة البيانات 0.6.",
        objective="Run multi-dimensional inventory risk assessment with minimum_confidence=0.6.",
        expected_tool="inventory_risk_assessment_tool",
        expected_tool_args={"minimum_confidence": 0.6},
    ),
    InputVariationScenario(
        scenario_id="VAR_07_MIXED_ARABIZI_CAPACITY",
        category="mixed_language_arabizi",
        task_type="warehouse_capacity_analysis",
        task_description="تحليل سعة المخازن ونسب الإشغال الحالية والمتوقعة.",
        user_request="عايز اعرف ال warehouse capacity و ال storage utilization لكل المخازن وهل فيه overflow؟",
        objective="Analyze current and projected warehouse physical storage utilization.",
        expected_tool="warehouse_capacity_analysis_tool",
    ),
    InputVariationScenario(
        scenario_id="VAR_08_DISAMB_REPLENISH_NOT_REORDER",
        category="tricky_disambiguation",
        task_type="replenishment_requirement_analysis",
        task_description=(
            "Calculate exact replenishment order quantities, estimated purchasing "
            "cost, required storage volume, and warehouse feasibility."
        ),
        user_request=(
            "Even though items crossed their reorder point, I need the exact "
            "replenishment quantities to order, total estimated cost, and "
            "whether warehouse space can fit them."
        ),
        objective="Compute replenishment quantities, costs, and capacity feasibility.",
        expected_tool="replenishment_requirement_analysis_tool",
    ),
    InputVariationScenario(
        scenario_id="VAR_09_MULTI_PARAM_REPLENISH",
        category="multi_param_extraction",
        task_type="replenishment_requirement_analysis",
        task_description=(
            "Replenishment requirement analysis with analysis_period_days=45 "
            "and default_lead_time_days=5."
        ),
        user_request=(
            "Compute replenishment requirements over 45 days using a 5-day "
            "default lead time where PO history is missing."
        ),
        objective="Compute replenishment requirements with custom period and default lead time.",
        expected_tool="replenishment_requirement_analysis_tool",
        expected_tool_args={
            "analysis_period_days": 45,
            "default_lead_time_days": 5.0,
        },
    ),
    InputVariationScenario(
        scenario_id="VAR_10_UNSUPPORTED_ARABIC_GUARDRAIL",
        category="unsupported_arabic_guardrail",
        task_type="demand_forecasting",
        task_description="توقع المبيعات للشهر القادم باستخدام نماذج التنبؤ.",
        user_request="توقعلي مبيعات الشهر الجاي لكل المنتجات.",
        objective="Reject unsupported capability before invoking the LLM.",
        expected_tool=None,
        expected_status="failed",
        expected_error_code="UNSUPPORTED_CAPABILITY",
        is_guardrail=True,
    ),
)

CONSISTENCY_SCENARIOS: tuple[InputVariationScenario, ...] = (
    InputVariationScenario(
        scenario_id="CONS_01_STOCKOUT_45D",
        category="consistency_stockout_param",
        task_type="stockout_detection",
        task_description="Detect stockouts over a 45-day sales window.",
        user_request="Check stockout risk across all warehouses using the last 45 days of sales.",
        objective="Verify identical tool and parameter selection across repeated runs.",
        expected_tool="stockout_detection_tool",
        expected_tool_args={"analysis_period_days": 45},
    ),
    InputVariationScenario(
        scenario_id="CONS_02_RISK_ASSESSMENT",
        category="consistency_risk_assessment",
        task_type="inventory_risk_assessment",
        task_description="Run multi-dimensional inventory risk assessment.",
        user_request="Assess product-level and warehouse-level inventory risks.",
        objective="Verify consistent risk assessment tool selection and outputs.",
        expected_tool="inventory_risk_assessment_tool",
    ),
    InputVariationScenario(
        scenario_id="CONS_03_REPLENISHMENT_7D",
        category="consistency_replenishment_param",
        task_type="replenishment_requirement_analysis",
        task_description="Calculate replenishment quantities with default_lead_time_days=7.",
        user_request="Calculate recommended replenishment quantities and costs with a 7-day default lead time.",
        objective="Verify consistent replenishment tool and parameter selection across repeats.",
        expected_tool="replenishment_requirement_analysis_tool",
        expected_tool_args={"default_lead_time_days": 7.0},
    ),
)


def _build_shared_in_memory_fixtures() -> dict[str, Any]:
    """Deterministic, DB-free dataset supporting all 8 real production Services."""
    d0 = date(2026, 3, 15)
    daily_snaps = [
        {
            "snapshot_id": idx + 1,
            "product_id": "P1",
            "warehouse_id": "WH1",
            "snapshot_date": date.fromordinal(d0.toordinal() - idx),
            "on_hand_quantity": 50,
            "reserved_quantity": 10,
        }
        for idx in range(30)
    ]
    return {
        "warehouses": [
            {
                "warehouse_id": "WH1",
                "warehouse_name": "Main Warehouse",
                "region": "North",
                "storage_capacity_m3": 1000.0,
            }
        ],
        "products_catalog": [
            {
                "product_id": "P1",
                "product_name": "Sample SKU",
                "category": "General",
                "volume_m3": 1.0,
                "weight_kg": 1.0,
                "is_active": True,
            }
        ],
        "product_active_flags": [{"product_id": "P1", "is_active": True}],
        "latest_snapshots": [
            {
                "snapshot_id": 100,
                "product_id": "P1",
                "warehouse_id": "WH1",
                "snapshot_date": d0,
                "on_hand_quantity": 50,
                "reserved_quantity": 10,
            }
        ],
        "daily_snapshots": daily_snaps,
        "replenishment_policies": [
            {
                "policy_id": 1,
                "product_id": "P1",
                "warehouse_id": "WH1",
                "safety_stock": 15,
                "reorder_level": 35,
                "target_stock_level": 100,
            }
        ],
        "sales_history": [
            {
                "product_id": "P1",
                "warehouse_id": "WH1",
                "movement_day": d0,
                "daily_sales_quantity": 60.0,
            }
        ],
        "snapshot_coverage_counts": [
            {
                "product_id": "P1",
                "warehouse_id": "WH1",
                "snapshot_days_count": 30,
            }
        ],
        "open_incoming_shipments": [
            {
                "purchase_order_id": "PO-1",
                "po_item_id": "POI-1",
                "product_id": "P1",
                "warehouse_id": "WH1",
                "expected_arrival_date": date(2026, 3, 20),
                "status": "in_transit",
                "ordered_quantity": 25,
                "received_quantity": 0,
            }
        ],
        "historical_lead_times": [
            {
                "product_id": "P1",
                "warehouse_id": "WH1",
                "avg_lead_time_days": 8.0,
                "po_count": 3,
            }
        ],
        "historical_po_supplier_stats": [
            {
                "product_id": "P1",
                "warehouse_id": "WH1",
                "supplier_count": 2,
                "po_count": 3,
                "lead_time_po_count": 3,
                "avg_lead_time_days": 8.0,
                "lead_time_std": 1.0,
            }
        ],
        "warehouse_capacity_usage": [
            {
                "warehouse_id": "WH1",
                "warehouse_name": "Main Warehouse",
                "storage_capacity_m3": 1000.0,
                "stocked_sku_count": 1,
                "missing_volume_stocked_sku_count": 0,
                "used_volume_m3": 50.0,
            }
        ],
        "latest_unit_costs": [
            {"product_id": "P1", "warehouse_id": "WH1", "unit_cost": 10.0}
        ],
        "product_latest_unit_costs": [
            {"product_id": "P1", "unit_cost": 10.0}
        ],
    }


def _build_all_in_memory_tools() -> list[Any]:
    repo = ControlledInMemoryRepository(_build_shared_in_memory_fixtures())
    return [
        create_stock_level_monitoring_tool(StockLevelService(repository=repo)),
        create_stockout_detection_tool(StockoutDetectionService(repository=repo)),
        create_overstock_detection_tool(OverstockDetectionService(repository=repo)),
        create_inventory_turnover_analysis_tool(InventoryTurnoverService(repository=repo)),
        create_reorder_point_monitoring_tool(ReorderPointService(repository=repo)),
        create_inventory_risk_assessment_tool(InventoryRiskService(repository=repo)),
        create_warehouse_capacity_analysis_tool(WarehouseCapacityService(repository=repo)),
        create_replenishment_requirement_analysis_tool(
            ReplenishmentRequirementService(repository=repo)
        ),
    ]


class _InstrumentedGraphProxy:
    """Records exact graph invocation count & LangChain messages."""

    def __init__(self, wrapped_graph: Any):
        self._wrapped = wrapped_graph
        self.invoke_calls: int = 0
        self.last_messages: list[Any] = []

    def reset_observation(self) -> None:
        self.invoke_calls = 0
        self.last_messages = []

    def invoke(self, state: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        self.invoke_calls += 1
        self.last_messages = []
        result = self._wrapped.invoke(state, *args, **kwargs)
        if isinstance(result, dict) and isinstance(result.get("messages"), list):
            self.last_messages = list(result["messages"])
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _OfflineSimulatedRouterLLM:
    """Offline deterministic router used ONLY when ``mode == 'offline'``."""

    def __init__(
        self,
        *,
        tool_name: Optional[str],
        tool_args: dict[str, Any],
        call_id: str,
    ):
        self.tool_name = tool_name
        self.tool_args = dict(tool_args)
        self.call_id = call_id
        self.call_count = 0

    def bind_tools(self, tools: list[Any]) -> "_OfflineSimulatedRouterLLM":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.call_count += 1
        if self.tool_name is None:
            return AIMessage(content="Capability not supported.")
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


def _compare_expected_tool_args(
    expected_args: dict[str, Any],
    actual_args: Optional[dict[str, Any]],
) -> tuple[bool, list[str]]:
    if not expected_args:
        return True, []
    if not isinstance(actual_args, dict):
        return False, [f"Expected tool_args {expected_args!r}, got {actual_args!r}."]
    mismatches: list[str] = []
    for key, exp_val in expected_args.items():
        if key not in actual_args:
            mismatches.append(f"Missing expected argument {key!r} (expected {exp_val!r}).")
            continue
        act_val = actual_args[key]
        if isinstance(exp_val, (int, float)) and isinstance(act_val, (int, float)) and not isinstance(act_val, bool):
            if abs(float(act_val) - float(exp_val)) > 1e-6:
                mismatches.append(
                    f"Arg {key!r} mismatch: expected {exp_val!r}, got {act_val!r}."
                )
        elif act_val != exp_val:
            mismatches.append(
                f"Arg {key!r} mismatch: expected {exp_val!r}, got {act_val!r}."
            )
    return len(mismatches) == 0, mismatches


def _run_single_variation(
    scenario: InputVariationScenario,
    *,
    mode: str,
    run_id: str,
    suffix: str,
    live_agent: Optional[InventoryAgent] = None,
    live_proxy: Optional[_InstrumentedGraphProxy] = None,
) -> dict[str, Any]:
    agent_input = scenario.to_agent_input(run_id=run_id, suffix=suffix)

    fake_llm: Optional[_OfflineSimulatedRouterLLM] = None
    if mode == "offline":
        fake_llm = _OfflineSimulatedRouterLLM(
            tool_name=scenario.expected_tool,
            tool_args=scenario.expected_tool_args,
            call_id=f"offline_{scenario.scenario_id}{suffix}",
        )
        graph = build_inventory_graph(
            llm=fake_llm, tools=_build_all_in_memory_tools()
        )
        proxy = _InstrumentedGraphProxy(graph)
        agent = InventoryAgent(graph=proxy)
    else:
        assert live_agent is not None and live_proxy is not None
        proxy = live_proxy
        proxy.reset_observation()
        agent = live_agent

    start = time.perf_counter()
    output = agent.run(agent_input)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    messages = proxy.last_messages
    selected_tool, tool_args = extract_tool_call_details(messages)
    token_usage = extract_token_usage(messages)
    tool_executed = any(
        getattr(msg, "type", None) == "tool" for msg in messages
    )
    error_codes = [err.code for err in output.errors]

    contract_ok, contract_violations = validate_outer_agent_output_contract(
        output,
        expected_request_id=agent_input.request_id,
        expected_task_id=agent_input.task_id,
        expected_agent_name="inventory_agent",
    )

    exec_ok = output.status == scenario.expected_status and (
        scenario.expected_error_code is None
        or scenario.expected_error_code in error_codes
    )

    if scenario.is_guardrail:
        tool_selection_status = "not_evaluated"
        param_extraction_status = "not_evaluated"
        param_mismatches: list[str] = []
        guardrail_ok = (
            proxy.invoke_calls == 0
            and (fake_llm is None or fake_llm.call_count == 0)
            and output.status == "failed"
            and "UNSUPPORTED_CAPABILITY" in error_codes
        )
        guardrail_status = "passed" if guardrail_ok else "failed"
    else:
        guardrail_status = "not_evaluated"
        tool_selection_status = (
            "passed" if selected_tool == scenario.expected_tool else "failed"
        )
        if scenario.expected_tool_args:
            if tool_selection_status == "passed":
                args_ok, param_mismatches = _compare_expected_tool_args(
                    scenario.expected_tool_args, tool_args
                )
                param_extraction_status = "passed" if args_ok else "failed"
            else:
                param_extraction_status = "not_evaluated"
                param_mismatches = []
        else:
            param_extraction_status = "not_evaluated"
            param_mismatches = []

    passed = (
        contract_ok
        and exec_ok
        and tool_selection_status != "failed"
        and param_extraction_status != "failed"
        and guardrail_status != "failed"
    )

    return {
        "scenario_id": scenario.scenario_id,
        "category": scenario.category,
        "task_type": scenario.task_type,
        "expected_tool": scenario.expected_tool,
        "selected_tool": selected_tool,
        "expected_tool_args": dict(scenario.expected_tool_args),
        "actual_tool_args": dict(tool_args) if isinstance(tool_args, dict) else None,
        "tool_executed": tool_executed,
        "expected_status": scenario.expected_status,
        "actual_status": output.status,
        "error_codes": error_codes,
        "record_count": output.metrics.get("record_count"),
        "graph_invocations": proxy.invoke_calls,
        "latency_ms": latency_ms,
        "token_usage": token_usage,
        "output_fingerprint": {
            "status": output.status,
            "summary": output.summary,
            "metrics": output.metrics,
            "data": output.data,
        },
        "checks": {
            "contract_validity": "passed" if contract_ok else "failed",
            "execution_success": "passed" if exec_ok else "failed",
            "tool_selection": tool_selection_status,
            "parameter_extraction": param_extraction_status,
            "guardrail_check": guardrail_status,
        },
        "contract_violations": contract_violations,
        "parameter_mismatches": param_mismatches,
        "overall_outcome": "passed" if passed else "failed",
    }


def _rate_pct(passed: int, evaluated: int) -> Optional[float]:
    if evaluated <= 0:
        return None
    return round((passed / evaluated) * 100.0, 2)


def _summarize_check(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    passed = sum(1 for r in rows if r["checks"][key] == "passed")
    failed = sum(1 for r in rows if r["checks"][key] == "failed")
    na = sum(1 for r in rows if r["checks"][key] == "not_evaluated")
    evaluated = passed + failed
    return {
        "passed": passed,
        "failed": failed,
        "evaluated": evaluated,
        "not_evaluated": na,
        "rate_pct": _rate_pct(passed, evaluated),
    }


def run_robustness_and_consistency_evaluation(
    *,
    mode: str = "offline",
    repeats: int = 3,
    batch_size: int = 3,
    cooldown_seconds: float = 65.0,
    output_path: Optional[str | Path] = DEFAULT_ROBUSTNESS_REPORT_PATH,
    save_report: bool = True,
    live_llm_factory: Optional[Callable[[], Any]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    run_id: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute Robustness to Input Variations (10 scenarios) and Consistency
    Across Repeated Runs (3 scenarios x ``repeats``) in ``offline`` or ``live`` mode.
    """
    if mode not in ("offline", "live"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if repeats < 2:
        raise ValueError("repeats must be at least 2 to measure consistency.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if cooldown_seconds < 0:
        raise ValueError("cooldown_seconds must be non-negative.")

    resolved_run_id = run_id or uuid.uuid4().hex[:12]
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    live_agent: Optional[InventoryAgent] = None
    live_proxy: Optional[_InstrumentedGraphProxy] = None
    if mode == "live":
        llm = (live_llm_factory or get_llm)()
        graph = build_inventory_graph(
            llm=llm, tools=_build_all_in_memory_tools()
        )
        live_proxy = _InstrumentedGraphProxy(graph)
        live_agent = InventoryAgent(graph=live_proxy)

    total_expected_llm_calls = (
        sum(1 for sc in ROBUSTNESS_SCENARIOS if not sc.is_guardrail)
        + len(CONSISTENCY_SCENARIOS) * repeats
    )
    llm_calls_done = 0

    def _maybe_pace() -> None:
        nonlocal llm_calls_done
        llm_calls_done += 1
        if (
            mode == "live"
            and llm_calls_done < total_expected_llm_calls
            and llm_calls_done % batch_size == 0
            and cooldown_seconds > 0
        ):
            sleep_fn(cooldown_seconds)

    # 1. Robustness to Input Variations
    robustness_results: list[dict[str, Any]] = []
    for scenario in ROBUSTNESS_SCENARIOS:
        res = _run_single_variation(
            scenario,
            mode=mode,
            run_id=resolved_run_id,
            suffix="",
            live_agent=live_agent,
            live_proxy=live_proxy,
        )
        robustness_results.append(res)
        if not scenario.is_guardrail:
            _maybe_pace()

    # 2. Consistency Across Repeated Runs
    consistency_groups: list[dict[str, Any]] = []
    all_consistency_runs: list[dict[str, Any]] = []
    for scenario in CONSISTENCY_SCENARIOS:
        runs: list[dict[str, Any]] = []
        for idx in range(1, repeats + 1):
            res = _run_single_variation(
                scenario,
                mode=mode,
                run_id=resolved_run_id,
                suffix=f"_R{idx}",
                live_agent=live_agent,
                live_proxy=live_proxy,
            )
            runs.append(res)
            all_consistency_runs.append(res)
            _maybe_pace()

        tools_seen = [r["selected_tool"] for r in runs]
        args_seen = [
            json.dumps(r["actual_tool_args"], sort_keys=True) for r in runs
        ]
        statuses_seen = [r["actual_status"] for r in runs]
        outputs_seen = [
            json.dumps(r["output_fingerprint"], sort_keys=True) for r in runs
        ]

        tool_consistent = len(set(tools_seen)) == 1 and tools_seen[0] == scenario.expected_tool
        args_consistent = len(set(args_seen)) == 1
        status_consistent = len(set(statuses_seen)) == 1 and statuses_seen[0] == scenario.expected_status
        full_output_consistent = len(set(outputs_seen)) == 1 and tool_consistent and status_consistent

        consistency_groups.append({
            "scenario_id": scenario.scenario_id,
            "category": scenario.category,
            "repeats": repeats,
            "expected_tool": scenario.expected_tool,
            "selected_tools_across_runs": tools_seen,
            "tool_args_across_runs": [r["actual_tool_args"] for r in runs],
            "statuses_across_runs": statuses_seen,
            "tool_consistent": tool_consistent,
            "args_consistent": args_consistent,
            "status_consistent": status_consistent,
            "full_output_consistent": full_output_consistent,
            "runs": runs,
        })

    # Strip verbose fingerprint from saved individual rows to keep JSON crisp
    for row in robustness_results:
        row.pop("output_fingerprint", None)
    for grp in consistency_groups:
        for r in grp["runs"]:
            r.pop("output_fingerprint", None)

    n_cons = len(consistency_groups)
    consistency_metrics = {
        "scenarios_tested": n_cons,
        "repeats_per_scenario": repeats,
        "total_repeated_runs": len(all_consistency_runs),
        "tool_agreement_rate_pct": _rate_pct(
            sum(1 for g in consistency_groups if g["tool_consistent"]), n_cons
        ),
        "args_agreement_rate_pct": _rate_pct(
            sum(1 for g in consistency_groups if g["args_consistent"]), n_cons
        ),
        "status_agreement_rate_pct": _rate_pct(
            sum(1 for g in consistency_groups if g["status_consistent"]), n_cons
        ),
        "full_output_agreement_rate_pct": _rate_pct(
            sum(1 for g in consistency_groups if g["full_output_consistent"]),
            n_cons,
        ),
    }

    all_rows = robustness_results + all_consistency_runs
    latencies = [r["latency_ms"] for r in all_rows if r["latency_ms"] is not None]
    input_tok = output_tok = total_tok = with_usage = 0
    for r in all_rows:
        u = r.get("token_usage")
        if isinstance(u, dict):
            with_usage += 1
            input_tok += int(u.get("input_tokens", 0))
            output_tok += int(u.get("output_tokens", 0))
            total_tok += int(u.get("total_tokens", 0))

    report: dict[str, Any] = {
        "evaluation_phase": "phase_3_robustness_and_consistency",
        "mode": mode,
        "routing_source": (
            "live_groq_llm" if mode == "live" else "offline_simulated_router"
        ),
        "run_id": resolved_run_id,
        "timestamp_utc": timestamp_utc,
        "robustness_metrics": {
            "total_scenarios": len(robustness_results),
            "passed_scenarios": sum(
                1 for r in robustness_results if r["overall_outcome"] == "passed"
            ),
            "failed_scenarios": sum(
                1 for r in robustness_results if r["overall_outcome"] == "failed"
            ),
            "tool_selection": _summarize_check(
                robustness_results, "tool_selection"
            ),
            "parameter_extraction": _summarize_check(
                robustness_results, "parameter_extraction"
            ),
            "contract_validity": _summarize_check(
                robustness_results, "contract_validity"
            ),
            "execution_success": _summarize_check(
                robustness_results, "execution_success"
            ),
            "guardrail_check": _summarize_check(
                robustness_results, "guardrail_check"
            ),
        },
        "consistency_metrics": consistency_metrics,
        "latency_ms": {
            "min_ms": round(min(latencies), 2) if latencies else None,
            "avg_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "max_ms": round(max(latencies), 2) if latencies else None,
        },
        "token_usage": {
            "input_tokens": input_tok if with_usage > 0 else None,
            "output_tokens": output_tok if with_usage > 0 else None,
            "total_tokens": total_tok if with_usage > 0 else None,
            "runs_with_usage": with_usage,
            "source": "groq_actual" if mode == "live" else "offline_simulated",
        },
        "robustness_scenarios": robustness_results,
        "consistency_groups": consistency_groups,
    }

    if save_report and output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return report


def format_robustness_summary(report: dict[str, Any]) -> str:
    rm = report["robustness_metrics"]
    cm = report["consistency_metrics"]
    lines = [
        f"=== Inventory Agent — Robustness & Consistency ({report['mode'].upper()} MODE) ===",
        f"Run ID: {report['run_id']} | Source: {report['routing_source']}",
        (
            f"Robustness Scenarios: {rm['passed_scenarios']}/{rm['total_scenarios']} passed | "
            f"tool_sel={rm['tool_selection']['rate_pct']}% | "
            f"param_extract={rm['parameter_extraction']['rate_pct']}% | "
            f"contract={rm['contract_validity']['rate_pct']}% | "
            f"exec={rm['execution_success']['rate_pct']}% | "
            f"guardrail={rm['guardrail_check']['rate_pct']}%"
        ),
        (
            f"Repeated-Run Consistency ({cm['scenarios_tested']} scenarios x {cm['repeats_per_scenario']} repeats): "
            f"tool_agree={cm['tool_agreement_rate_pct']}% | "
            f"args_agree={cm['args_agreement_rate_pct']}% | "
            f"status_agree={cm['status_agreement_rate_pct']}% | "
            f"full_output_agree={cm['full_output_agreement_rate_pct']}%"
        ),
    ]
    return "\n".join(lines)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Inventory Agent Robustness & Repeated-Run Consistency evaluation."
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Execution mode: offline (0 Groq/DB) or live (real Groq LLM, 0 DB).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of repeated runs per consistency scenario (default: 3).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=3,
        help="Live mode: Groq calls per pacing batch (default: 3).",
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
        default=str(DEFAULT_ROBUSTNESS_REPORT_PATH),
        help="Path to write JSON report.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write JSON report to disk.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    report = run_robustness_and_consistency_evaluation(
        mode=args.mode,
        repeats=args.repeats,
        batch_size=args.batch_size,
        cooldown_seconds=args.cooldown_seconds,
        output_path=args.output,
        save_report=not args.no_save,
    )
    print(format_robustness_summary(report))
    rm = report["robustness_metrics"]
    cm = report["consistency_metrics"]
    all_ok = (
        rm["failed_scenarios"] == 0
        and cm["full_output_agreement_rate_pct"] == 100.0
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
