"""
Evaluation scenarios, pure-Python contract validators, capability-specific
data sanity validators, and deterministic offline fixtures for the standalone
Inventory Agent.

IMPORTANT: Do not import ``unittest`` in this module because
``app.agents.inventory.config.logging.is_logging_enabled()`` disables JSONL
logging when ``unittest`` is loaded in ``sys.modules``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
import re
from typing import Any, Callable, Optional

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
from app.contracts.agent_output import (
    AgentError,
    AgentOutput,
    Finding,
    Recommendation,
)


VALID_AGENT_STATUSES = {"completed", "partial", "failed"}

_SENSITIVE_PATTERNS = (
    re.compile(r"\b(?:gsk|sk)-[A-Za-z0-9_\-]+\b"),
    re.compile(r"\bBearer\s+(?!\[REDACTED\])\S+", re.IGNORECASE),
    re.compile(r"postgres(?:ql)?(?:\+\w+)?://\S+", re.IGNORECASE),
    re.compile(r"\[SQL:.*?\]", re.IGNORECASE | re.DOTALL),
    re.compile(
        r"\b(?:api[_-]?key|password|passwd|secret|token)\s*[:=]\s*"
        r"(?!\[REDACTED\])['\"]?[^\s,'\";}\]]+",
        re.IGNORECASE,
    ),
)

_STOCKOUT_STATUSES = {"out_of_stock", "at_risk", "healthy", "insufficient_data"}
_OVERSTOCK_STATUSES = {"overstock", "healthy", "insufficient_data"}
_OVERSTOCK_REASONS = {"exceeds_target_stock", "exceeds_days_of_supply", "both"}
_TURNOVER_STATUSES = {
    "fast_moving",
    "healthy",
    "slow_moving",
    "insufficient_data",
}
_TURNOVER_INSUFFICIENT_REASONS = {
    "missing_sales_data",
    "no_sales",
    "insufficient_snapshot_coverage",
    "zero_average_inventory",
}
_REORDER_STATUSES = {
    "below_safety_stock",
    "reorder_required",
    "preventive_reorder",
    "on_order_below_reorder",
    "near_reorder",
    "healthy",
    "insufficient_data",
}
_REORDER_DEMAND_CLASSES = {
    "fast_moving",
    "medium_moving",
    "slow_moving",
    "insufficient_data",
}
_REORDER_INSUFFICIENT_REASONS = {
    "missing_policy",
    "invalid_policy",
    "missing_sales_data",
    "no_sales",
    "missing_lead_time",
}
_RISK_STATUSES = {"critical", "high", "medium", "low", "insufficient_data"}
_WAREHOUSE_CAPACITY_STATUSES = {
    "over_capacity",
    "critical",
    "high",
    "medium",
    "optimal",
    "underutilized",
    "insufficient_data",
}
_REPLENISHMENT_STATUSES = {
    "urgent_replenishment",
    "expedite_incoming_order",
    "replenishment_required",
    "preventive_replenishment",
    "covered_by_incoming_orders",
    "no_replenishment_needed",
    "not_applicable_discontinued",
    "insufficient_data",
}
_REPLENISHMENT_POSITIVE_STATUSES = {
    "urgent_replenishment",
    "replenishment_required",
    "preventive_replenishment",
}
_REPLENISHMENT_ZERO_STATUSES = {
    "expedite_incoming_order",
    "covered_by_incoming_orders",
    "no_replenishment_needed",
    "not_applicable_discontinued",
}


def _is_valid_iso_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_agent_output_contract(
    result: Any,
    *,
    expected_request_id: str,
    expected_task_id: str,
    expected_agent_name: str = "inventory_agent",
    check_sensitive_leakage: bool = True,
) -> tuple[bool, list[str]]:
    """
    Validate ``AgentOutput`` conformance against ``app/contracts/agent_output.py``
    without relying on ``unittest``.
    """
    violations: list[str] = []

    if not isinstance(result, AgentOutput):
        return False, [
            f"Expected AgentOutput instance, got {type(result).__name__}."
        ]

    try:
        AgentOutput.model_validate(result.model_dump())
    except Exception as exc:
        violations.append(f"Pydantic model_validate failed: {exc}")

    if result.status not in VALID_AGENT_STATUSES:
        violations.append(f"Invalid AgentOutput.status: {result.status!r}")

    if result.request_id != expected_request_id:
        violations.append(
            f"request_id mismatch: expected {expected_request_id!r}, "
            f"got {result.request_id!r}"
        )

    if result.task_id != expected_task_id:
        violations.append(
            f"task_id mismatch: expected {expected_task_id!r}, "
            f"got {result.task_id!r}"
        )

    if result.agent_name != expected_agent_name:
        violations.append(
            f"agent_name mismatch: expected {expected_agent_name!r}, "
            f"got {result.agent_name!r}"
        )

    if not isinstance(result.summary, str) or not result.summary.strip():
        violations.append("summary must be a non-empty string.")

    if not isinstance(result.data, dict):
        violations.append("data must be a dict.")

    if not isinstance(result.metrics, dict):
        violations.append("metrics must be a dict.")

    if not isinstance(result.findings, list) or any(
        not isinstance(item, Finding) for item in result.findings
    ):
        violations.append("findings must be a list of Finding instances.")

    if not isinstance(result.assumptions, list) or any(
        not isinstance(item, str) for item in result.assumptions
    ):
        violations.append("assumptions must be a list of str.")

    if not isinstance(result.risks, list) or any(
        not isinstance(item, str) for item in result.risks
    ):
        violations.append("risks must be a list of str.")

    if not isinstance(result.recommendations, list) or any(
        not isinstance(item, Recommendation) for item in result.recommendations
    ):
        violations.append(
            "recommendations must be a list of Recommendation instances."
        )

    if not isinstance(result.errors, list):
        violations.append("errors must be a list of AgentError instances.")
    else:
        for idx, err in enumerate(result.errors):
            if not isinstance(err, AgentError):
                violations.append(f"errors[{idx}] is not an AgentError.")
                continue
            if not isinstance(err.code, str) or not err.code.strip():
                violations.append(f"errors[{idx}].code must be non-empty str.")
            if not isinstance(err.message, str) or not err.message.strip():
                violations.append(
                    f"errors[{idx}].message must be non-empty str."
                )

    if result.status == "completed" and result.errors:
        violations.append(
            f"Completed status must have empty errors, found {len(result.errors)}."
        )
    if result.status == "failed" and not result.errors:
        violations.append("Failed status must include at least one AgentError.")

    if check_sensitive_leakage:
        texts = [result.summary] + [
            err.message for err in result.errors if isinstance(err, AgentError)
        ]
        for text in texts:
            for pattern in _SENSITIVE_PATTERNS:
                if pattern.search(text):
                    violations.append(
                        f"Sensitive pattern leaked in output text: {pattern.pattern}"
                    )

    return len(violations) == 0, violations


# ---------------------------------------------------------------------------
# Capability-Specific Data Sanity Validators
# ---------------------------------------------------------------------------


def _check_unique_pairs(
    rows: list[dict[str, Any]],
    violations: list[str],
    *,
    label: str,
) -> None:
    seen: set[tuple[Any, Any]] = set()
    for idx, row in enumerate(rows):
        pair = (row.get("product_id"), row.get("warehouse_id"))
        if pair in seen:
            violations.append(
                f"{label}[{idx}] duplicate (product_id, warehouse_id): {pair}"
            )
        seen.add(pair)


def _validate_stock_level_sanity(
    output: AgentOutput,
    *,
    require_non_empty: bool = True,
) -> tuple[bool, list[str]]:
    violations: list[str] = []
    rows = output.data.get("stock_levels")
    record_count = output.data.get("record_count")

    if not isinstance(rows, list):
        return False, ["data.stock_levels must be a list."]
    if record_count != len(rows) or output.metrics.get("record_count") != len(rows):
        violations.append(
            "record_count mismatch between data, metrics, and stock_levels."
        )
    if require_non_empty and len(rows) == 0:
        violations.append("Expected non-empty stock_levels.")

    _check_unique_pairs(rows, violations, label="stock_levels")
    for idx, row in enumerate(rows):
        on_hand = row.get("on_hand_quantity")
        reserved = row.get("reserved_quantity")
        available = row.get("available_quantity")
        if not (_is_number(on_hand) and _is_number(reserved) and _is_number(available)):
            violations.append(f"stock_levels[{idx}] quantities must be numeric.")
        elif available != on_hand - reserved:
            violations.append(
                f"stock_levels[{idx}] available ({available}) != "
                f"on_hand ({on_hand}) - reserved ({reserved})."
            )
        snap_date = row.get("snapshot_date")
        if snap_date is not None and not _is_valid_iso_date(snap_date):
            violations.append(
                f"stock_levels[{idx}] invalid ISO snapshot_date: {snap_date!r}"
            )

    return len(violations) == 0, violations


def _validate_stockout_sanity(
    output: AgentOutput,
    *,
    require_non_empty: bool = True,
) -> tuple[bool, list[str]]:
    violations: list[str] = []
    rows = output.data.get("stockout_results")
    record_count = output.data.get("record_count")

    if not isinstance(rows, list):
        return False, ["data.stockout_results must be a list."]
    if record_count != len(rows) or output.metrics.get("record_count") != len(rows):
        violations.append("record_count mismatch in stockout_detection.")
    if require_non_empty and len(rows) == 0:
        violations.append("Expected non-empty stockout_results.")

    _check_unique_pairs(rows, violations, label="stockout_results")
    for idx, row in enumerate(rows):
        status = row.get("status")
        as_of = row.get("as_of_date")
        proj = row.get("projected_stockout_date")
        avail = row.get("available_quantity")
        demand = row.get("average_daily_demand")
        days_rem = row.get("days_of_inventory_remaining")

        if status not in _STOCKOUT_STATUSES:
            violations.append(f"stockout_results[{idx}] invalid status: {status!r}")
            continue
        if as_of is not None and not _is_valid_iso_date(as_of):
            violations.append(f"stockout_results[{idx}] invalid as_of_date: {as_of!r}")

        if status == "out_of_stock":
            if not _is_number(avail) or avail > 0:
                violations.append(
                    f"stockout_results[{idx}] out_of_stock requires available <= 0."
                )
            if days_rem != 0:
                violations.append(
                    f"stockout_results[{idx}] out_of_stock requires days_of_inventory_remaining == 0."
                )
            if proj != as_of:
                violations.append(
                    f"stockout_results[{idx}] out_of_stock requires projected_stockout_date == as_of_date."
                )
            if demand is not None:
                violations.append(
                    f"stockout_results[{idx}] out_of_stock requires average_daily_demand is None."
                )
        elif status == "at_risk":
            if not (_is_valid_iso_date(proj) and _is_valid_iso_date(as_of)):
                violations.append(
                    f"stockout_results[{idx}] at_risk requires valid ISO projected_stockout_date and as_of_date."
                )
            elif date.fromisoformat(proj) <= date.fromisoformat(as_of):
                violations.append(
                    f"stockout_results[{idx}] at_risk requires projected_stockout_date > as_of_date."
                )
        elif status == "healthy":
            if proj is not None:
                violations.append(
                    f"stockout_results[{idx}] healthy requires projected_stockout_date is None."
                )
            if not _is_number(demand) or demand <= 0:
                violations.append(
                    f"stockout_results[{idx}] healthy requires average_daily_demand > 0."
                )
        elif status == "insufficient_data":
            if proj is not None or days_rem is not None:
                violations.append(
                    f"stockout_results[{idx}] insufficient_data requires projected_stockout_date and days_of_inventory_remaining to be None."
                )
            if demand is not None and demand != 0:
                violations.append(
                    f"stockout_results[{idx}] insufficient_data requires average_daily_demand in (None, 0)."
                )

    return len(violations) == 0, violations


def _validate_overstock_sanity(
    output: AgentOutput,
    *,
    require_non_empty: bool = True,
) -> tuple[bool, list[str]]:
    violations: list[str] = []
    rows = output.data.get("overstock_results")
    record_count = output.data.get("record_count")

    if not isinstance(rows, list):
        return False, ["data.overstock_results must be a list."]
    if record_count != len(rows) or output.metrics.get("record_count") != len(rows):
        violations.append("record_count mismatch in overstock_detection.")
    if require_non_empty and len(rows) == 0:
        violations.append("Expected non-empty overstock_results.")

    _check_unique_pairs(rows, violations, label="overstock_results")
    for idx, row in enumerate(rows):
        status = row.get("status")
        reason = row.get("overstock_reason")
        avail = row.get("available_quantity")
        target = row.get("target_stock_level")
        excess = row.get("excess_over_target")
        dos = row.get("days_of_supply")

        if status not in _OVERSTOCK_STATUSES:
            violations.append(f"overstock_results[{idx}] invalid status: {status!r}")
            continue

        if status == "overstock":
            if reason not in _OVERSTOCK_REASONS:
                violations.append(
                    f"overstock_results[{idx}] invalid overstock_reason: {reason!r}"
                )
            if not _is_number(avail) or avail <= 0:
                violations.append(
                    f"overstock_results[{idx}] overstock requires available_quantity > 0."
                )
        else:
            if reason is not None:
                violations.append(
                    f"overstock_results[{idx}] non-overstock must have overstock_reason=None."
                )

        if target is not None:
            if not _is_number(excess) or excess < 0:
                violations.append(
                    f"overstock_results[{idx}] excess_over_target must be >= 0 when target_stock_level is set."
                )
        else:
            if excess is not None:
                violations.append(
                    f"overstock_results[{idx}] excess_over_target must be None when target_stock_level is None."
                )

        if status == "insufficient_data":
            if not _is_number(avail) or avail <= 0:
                violations.append(
                    f"overstock_results[{idx}] insufficient_data requires available_quantity > 0."
                )
            if target is not None or dos is not None:
                violations.append(
                    f"overstock_results[{idx}] insufficient_data requires target_stock_level=None and days_of_supply=None."
                )

    return len(violations) == 0, violations


def _validate_turnover_sanity(
    output: AgentOutput,
    *,
    require_non_empty: bool = True,
) -> tuple[bool, list[str]]:
    violations: list[str] = []
    rows = output.data.get("turnover_results")
    record_count = output.data.get("record_count")

    if not isinstance(rows, list):
        return False, ["data.turnover_results must be a list."]
    if record_count != len(rows) or output.metrics.get("record_count") != len(rows):
        violations.append("record_count mismatch in inventory_turnover_analysis.")
    if require_non_empty and len(rows) == 0:
        violations.append("Expected non-empty turnover_results.")

    _check_unique_pairs(rows, violations, label="turnover_results")
    for idx, row in enumerate(rows):
        status = row.get("status")
        reason = row.get("insufficient_data_reason")
        snap_days = row.get("snapshot_days_count")
        period_days = row.get("analysis_period_days")
        units_sold = row.get("units_sold")
        avg_inv = row.get("average_inventory")
        p_ratio = row.get("period_turnover_ratio")
        a_ratio = row.get("annualized_turnover_ratio")
        dio = row.get("days_inventory_outstanding")

        if status not in _TURNOVER_STATUSES:
            violations.append(f"turnover_results[{idx}] invalid status: {status!r}")
            continue
        if (
            not isinstance(snap_days, int)
            or not isinstance(period_days, int)
            or not (0 <= snap_days <= period_days)
        ):
            violations.append(
                f"turnover_results[{idx}] invalid snapshot_days_count ({snap_days}) vs analysis_period_days ({period_days})."
            )

        if status == "insufficient_data":
            if reason not in _TURNOVER_INSUFFICIENT_REASONS:
                violations.append(
                    f"turnover_results[{idx}] invalid insufficient_data_reason: {reason!r}"
                )
            if p_ratio is not None or a_ratio is not None or dio is not None:
                violations.append(
                    f"turnover_results[{idx}] insufficient_data requires ratios and DIO to be None."
                )
        else:
            if reason is not None:
                violations.append(
                    f"turnover_results[{idx}] classified turnover must have insufficient_data_reason=None."
                )
            if not _is_number(units_sold) or units_sold <= 0:
                violations.append(
                    f"turnover_results[{idx}] classified turnover requires units_sold > 0."
                )
            if not _is_number(avg_inv) or avg_inv <= 0:
                violations.append(
                    f"turnover_results[{idx}] classified turnover requires average_inventory > 0."
                )
            if (
                not _is_number(p_ratio)
                or p_ratio < 0
                or not _is_number(a_ratio)
                or a_ratio < 0
                or not _is_number(dio)
                or dio < 0
            ):
                violations.append(
                    f"turnover_results[{idx}] ratios and DIO must be non-negative numbers."
                )

    return len(violations) == 0, violations


def _validate_reorder_point_sanity(
    output: AgentOutput,
    *,
    require_non_empty: bool = True,
) -> tuple[bool, list[str]]:
    violations: list[str] = []
    rows = output.data.get("reorder_results")
    record_count = output.data.get("record_count")

    if not isinstance(rows, list):
        return False, ["data.reorder_results must be a list."]
    if record_count != len(rows) or output.metrics.get("record_count") != len(rows):
        violations.append("record_count mismatch in reorder_point_monitoring.")
    if require_non_empty and len(rows) == 0:
        violations.append("Expected non-empty reorder_results.")

    _check_unique_pairs(rows, violations, label="reorder_results")
    for idx, row in enumerate(rows):
        status = row.get("status")
        demand_cls = row.get("demand_classification")
        avail = row.get("available_quantity")
        incoming = row.get("incoming_quantity")
        inv_pos = row.get("inventory_position")
        prev_thresh = row.get("preventive_reorder_threshold")
        eff_rop = row.get("effective_reorder_point")
        reason = row.get("insufficient_data_reason")

        if status not in _REORDER_STATUSES:
            violations.append(f"reorder_results[{idx}] invalid status: {status!r}")
            continue
        if demand_cls not in _REORDER_DEMAND_CLASSES:
            violations.append(
                f"reorder_results[{idx}] invalid demand_classification: {demand_cls!r}"
            )
        if not (_is_number(avail) and _is_number(incoming) and _is_number(inv_pos)):
            violations.append(
                f"reorder_results[{idx}] quantities must be numeric."
            )
        elif inv_pos != avail + incoming:
            violations.append(
                f"reorder_results[{idx}] inventory_position ({inv_pos}) != available ({avail}) + incoming ({incoming})."
            )
        if demand_cls != "fast_moving" and prev_thresh is not None:
            violations.append(
                f"reorder_results[{idx}] preventive_reorder_threshold must be None when demand_classification != 'fast_moving'."
            )
        if status == "insufficient_data":
            if reason not in _REORDER_INSUFFICIENT_REASONS:
                violations.append(
                    f"reorder_results[{idx}] invalid insufficient_data_reason: {reason!r}"
                )
        else:
            if reason is not None:
                violations.append(
                    f"reorder_results[{idx}] non-insufficient_data row must have insufficient_data_reason=None."
                )
        if status in {
            "reorder_required",
            "preventive_reorder",
            "on_order_below_reorder",
            "near_reorder",
            "healthy",
        }:
            if eff_rop is None:
                violations.append(
                    f"reorder_results[{idx}] status {status!r} requires effective_reorder_point is not None."
                )

    return len(violations) == 0, violations


def _validate_risk_assessment_sanity(
    output: AgentOutput,
    *,
    require_non_empty: bool = True,
) -> tuple[bool, list[str]]:
    violations: list[str] = []
    rows = output.data.get("risk_results")
    wh_summary = output.data.get("warehouse_capacity_summary")
    record_count = output.data.get("record_count")

    if not isinstance(rows, list):
        return False, ["data.risk_results must be a list."]
    if not isinstance(wh_summary, list):
        return False, ["data.warehouse_capacity_summary must be a list."]
    if record_count != len(rows) or output.metrics.get("record_count") != len(rows):
        violations.append("record_count mismatch in inventory_risk_assessment.")
    if require_non_empty and len(rows) == 0:
        violations.append("Expected non-empty risk_results.")
    if not output.assumptions:
        violations.append("inventory_risk_assessment must include non-empty assumptions.")

    for w_idx, wh in enumerate(wh_summary):
        if wh.get("scope") != "warehouse_level":
            violations.append(
                f"warehouse_capacity_summary[{w_idx}] must have scope='warehouse_level'."
            )

    _check_unique_pairs(rows, violations, label="risk_results")
    for idx, row in enumerate(rows):
        if "risk_level" in row:
            violations.append(
                f"risk_results[{idx}] must not contain duplicate 'risk_level' key."
            )
        status = row.get("status")
        overall = row.get("overall_risk_score")
        weighted = row.get("weighted_risk_score")
        floor_applied = row.get("critical_floor_applied")
        crit_detected = row.get("critical_dimension_detected")

        if status not in _RISK_STATUSES:
            violations.append(f"risk_results[{idx}] invalid status: {status!r}")
            continue

        if floor_applied:
            if not crit_detected:
                violations.append(
                    f"risk_results[{idx}] critical_floor_applied requires critical_dimension_detected=True."
                )
            if status != "critical":
                violations.append(
                    f"risk_results[{idx}] critical_floor_applied requires status='critical'."
                )
            if overall != 75.0:
                violations.append(
                    f"risk_results[{idx}] critical_floor_applied requires overall_risk_score == 75.0."
                )
            if not _is_number(weighted) or weighted > 75.0:
                violations.append(
                    f"risk_results[{idx}] critical_floor_applied requires weighted_risk_score <= 75.0."
                )

        if crit_detected:
            if status != "critical":
                violations.append(
                    f"risk_results[{idx}] critical_dimension_detected requires status='critical'."
                )
            if not _is_number(overall) or overall < 75.0:
                violations.append(
                    f"risk_results[{idx}] critical_dimension_detected requires overall_risk_score >= 75.0."
                )
        else:
            if floor_applied:
                violations.append(
                    f"risk_results[{idx}] critical_floor_applied must be False when critical_dimension_detected is False."
                )

        if status == "insufficient_data" and overall is not None:
            violations.append(
                f"risk_results[{idx}] insufficient_data requires overall_risk_score is None."
            )

    metric_sum = sum(
        int(output.metrics.get(key, 0))
        for key in (
            "critical_count",
            "high_count",
            "medium_count",
            "low_count",
            "insufficient_data_count",
        )
    )
    if metric_sum != len(rows):
        violations.append(
            f"Risk metrics status count sum ({metric_sum}) != record_count ({len(rows)})."
        )

    return len(violations) == 0, violations


def _validate_warehouse_capacity_sanity(
    output: AgentOutput,
    *,
    require_non_empty: bool = True,
) -> tuple[bool, list[str]]:
    violations: list[str] = []
    rows = output.data.get("warehouse_results")
    record_count = output.data.get("record_count")

    if not isinstance(rows, list):
        return False, ["data.warehouse_results must be a list."]
    if record_count != len(rows) or output.metrics.get("record_count") != len(rows):
        violations.append("record_count mismatch in warehouse_capacity_analysis.")
    if require_non_empty and len(rows) == 0:
        violations.append("Expected non-empty warehouse_results.")
    if not output.assumptions:
        violations.append("warehouse_capacity_analysis must include non-empty assumptions.")

    seen_wh: set[Any] = set()
    for idx, row in enumerate(rows):
        wh_id = row.get("warehouse_id")
        if wh_id in seen_wh:
            violations.append(f"warehouse_results[{idx}] duplicate warehouse_id: {wh_id!r}")
        seen_wh.add(wh_id)

        status = row.get("status")
        proj_status = row.get("projected_status")
        as_of = row.get("as_of_date")
        curr_complete = row.get("current_data_complete")
        inc_complete = row.get("incoming_volume_complete")
        proj_complete = row.get("projected_data_complete")
        used_vol = row.get("used_volume_m3")
        proj_used = row.get("projected_used_volume_m3")
        curr_util = row.get("current_utilization_pct")
        proj_util = row.get("projected_utilization_pct")
        breach = row.get("incoming_breach_risk")
        reason = row.get("insufficient_data_reason")

        if status not in _WAREHOUSE_CAPACITY_STATUSES:
            violations.append(f"warehouse_results[{idx}] invalid status: {status!r}")
        if proj_status not in _WAREHOUSE_CAPACITY_STATUSES:
            violations.append(
                f"warehouse_results[{idx}] invalid projected_status: {proj_status!r}"
            )
        if as_of is not None and not _is_valid_iso_date(as_of):
            violations.append(f"warehouse_results[{idx}] invalid as_of_date: {as_of!r}")

        if proj_complete is True:
            if not (curr_complete is True and inc_complete is True):
                violations.append(
                    f"warehouse_results[{idx}] projected_data_complete requires current and incoming completeness."
                )
            if not (_is_number(used_vol) and _is_number(proj_used)) or proj_used < used_vol:
                violations.append(
                    f"warehouse_results[{idx}] projected_used_volume_m3 must be >= used_volume_m3."
                )
            if not (_is_number(curr_util) and _is_number(proj_util)) or proj_util < curr_util:
                violations.append(
                    f"warehouse_results[{idx}] projected_utilization_pct must be >= current_utilization_pct."
                )
            if proj_status == "insufficient_data":
                violations.append(
                    f"warehouse_results[{idx}] projected_data_complete cannot have projected_status='insufficient_data'."
                )
            if not isinstance(breach, bool):
                violations.append(
                    f"warehouse_results[{idx}] incoming_breach_risk must be bool when projected_data_complete is True."
                )
        else:
            if any(
                row.get(k) is not None
                for k in (
                    "projected_used_volume_m3",
                    "projected_available_capacity_m3",
                    "projected_overflow_volume_m3",
                    "projected_utilization_pct",
                )
            ):
                violations.append(
                    f"warehouse_results[{idx}] incomplete projected data must withhold all projected_* numeric fields."
                )
            if proj_status != "insufficient_data":
                violations.append(
                    f"warehouse_results[{idx}] incomplete projected data requires projected_status='insufficient_data'."
                )
            if breach is not None:
                violations.append(
                    f"warehouse_results[{idx}] incomplete projected data requires incoming_breach_risk=None."
                )
            if reason is None:
                violations.append(
                    f"warehouse_results[{idx}] incomplete projected data requires non-null insufficient_data_reason."
                )

    metric_sum = sum(
        int(output.metrics.get(key, 0))
        for key in (
            "over_capacity_warehouses",
            "critical_warehouses",
            "high_utilization_warehouses",
            "medium_utilization_warehouses",
            "optimal_warehouses",
            "underutilized_warehouses",
            "insufficient_data_warehouses",
        )
    )
    if metric_sum != len(rows):
        violations.append(
            f"Warehouse capacity metrics status sum ({metric_sum}) != record_count ({len(rows)})."
        )

    return len(violations) == 0, violations


def _validate_replenishment_sanity(
    output: AgentOutput,
    *,
    require_non_empty: bool = True,
) -> tuple[bool, list[str]]:
    violations: list[str] = []
    rows = output.data.get("replenishment_results")
    wh_summary = output.data.get("warehouse_replenishment_summary")
    record_count = output.data.get("record_count")

    if not isinstance(rows, list):
        return False, ["data.replenishment_results must be a list."]
    if not isinstance(wh_summary, list):
        return False, ["data.warehouse_replenishment_summary must be a list."]
    if record_count != len(rows) or output.metrics.get("record_count") != len(rows):
        violations.append("record_count mismatch in replenishment_requirement_analysis.")
    if require_non_empty and len(rows) == 0:
        violations.append("Expected non-empty replenishment_results.")
    if require_non_empty and len(wh_summary) == 0:
        violations.append("Expected non-empty warehouse_replenishment_summary.")
    if not output.assumptions:
        violations.append(
            "replenishment_requirement_analysis must include non-empty assumptions."
        )

    _check_unique_pairs(rows, violations, label="replenishment_results")
    for idx, row in enumerate(rows):
        status = row.get("status")
        req = row.get("replenishment_required")
        qty = row.get("recommended_replenishment_quantity")
        qty_complete = row.get("quantity_complete")
        cost = row.get("estimated_replenishment_cost")
        vol = row.get("required_volume_m3")
        reason = row.get("insufficient_data_reason")

        if status not in _REPLENISHMENT_STATUSES:
            violations.append(f"replenishment_results[{idx}] invalid status: {status!r}")
            continue

        if status in _REPLENISHMENT_POSITIVE_STATUSES:
            if req is not True:
                violations.append(
                    f"replenishment_results[{idx}] status {status!r} requires replenishment_required=True."
                )
            if not isinstance(qty, int) or qty < 1:
                violations.append(
                    f"replenishment_results[{idx}] status {status!r} requires recommended_replenishment_quantity >= 1."
                )
            if qty_complete is not True or reason is not None:
                violations.append(
                    f"replenishment_results[{idx}] status {status!r} requires quantity_complete=True and insufficient_data_reason=None."
                )
        elif status in _REPLENISHMENT_ZERO_STATUSES:
            if req is not False or qty != 0 or qty_complete is not True:
                violations.append(
                    f"replenishment_results[{idx}] status {status!r} requires replenishment_required=False, qty=0, quantity_complete=True."
                )
            if cost != 0.0 or vol != 0.0:
                violations.append(
                    f"replenishment_results[{idx}] status {status!r} requires cost==0.0 and volume==0.0."
                )
        elif status == "insufficient_data":
            if req is not None or qty is not None or qty_complete is not False:
                violations.append(
                    f"replenishment_results[{idx}] insufficient_data requires replenishment_required=None, qty=None, quantity_complete=False."
                )
            if reason is None:
                violations.append(
                    f"replenishment_results[{idx}] insufficient_data requires non-null insufficient_data_reason."
                )

    inc_qty = output.metrics.get("incomplete_quantity_items", 0)
    inc_cost = output.metrics.get("incomplete_cost_items", 0)
    inc_vol = output.metrics.get("incomplete_volume_items", 0)

    if inc_qty > 0 and output.metrics.get("total_recommended_units") is not None:
        violations.append(
            "total_recommended_units must be None when incomplete_quantity_items > 0."
        )
    if (inc_qty > 0 or inc_cost > 0) and output.metrics.get("total_estimated_cost") is not None:
        violations.append(
            "total_estimated_cost must be None when quantity or cost is incomplete."
        )
    if (inc_qty > 0 or inc_vol > 0) and output.metrics.get("total_required_volume_m3") is not None:
        violations.append(
            "total_required_volume_m3 must be None when quantity or volume is incomplete."
        )

    for w_idx, wh in enumerate(wh_summary):
        proj_ok = wh.get("warehouse_projected_data_complete")
        proj_avail = wh.get("projected_available_capacity_m3")
        req_vol = wh.get("total_required_volume_m3")
        feasible = wh.get("capacity_feasible")

        if not proj_ok or proj_avail is None or req_vol is None:
            if feasible is not None:
                violations.append(
                    f"warehouse_replenishment_summary[{w_idx}] capacity_feasible must be None when inputs are incomplete."
                )
        else:
            expected_feasible = req_vol <= proj_avail
            if feasible is not expected_feasible:
                violations.append(
                    f"warehouse_replenishment_summary[{w_idx}] capacity_feasible ({feasible}) != ({req_vol} <= {proj_avail})."
                )

    return len(violations) == 0, violations


def _validate_edge_empty_snapshots_sanity(
    output: AgentOutput,
) -> tuple[bool, list[str]]:
    passed, violations = _validate_stock_level_sanity(
        output, require_non_empty=False
    )
    if output.data.get("record_count") != 0:
        violations.append(
            f"EDGE_EMPTY_SNAPSHOTS expected record_count=0, got {output.data.get('record_count')!r}"
        )
    if output.data.get("stock_levels") != []:
        violations.append("EDGE_EMPTY_SNAPSHOTS expected empty stock_levels list.")
    return len(violations) == 0, violations


def _validate_edge_missing_sales_and_policy_sanity(
    output: AgentOutput,
) -> tuple[bool, list[str]]:
    _, violations = _validate_overstock_sanity(output, require_non_empty=True)
    rows = output.data.get("overstock_results", [])
    if not any(r.get("status") == "insufficient_data" for r in rows):
        violations.append(
            "EDGE_MISSING_SALES_AND_POLICY expected at least one insufficient_data row."
        )
    return len(violations) == 0, violations


def _validate_edge_incomplete_replenishment_sanity(
    output: AgentOutput,
) -> tuple[bool, list[str]]:
    _, violations = _validate_replenishment_sanity(output, require_non_empty=True)
    rows = output.data.get("replenishment_results", [])
    reasons = {r.get("insufficient_data_reason") for r in rows}
    if "missing_snapshot" not in reasons:
        violations.append(
            "EDGE_INCOMPLETE_REPLENISHMENT expected a 'missing_snapshot' row."
        )
    if "missing_policy" not in reasons:
        violations.append(
            "EDGE_INCOMPLETE_REPLENISHMENT expected a 'missing_policy' row."
        )
    if output.metrics.get("incomplete_quantity_items", 0) <= 0:
        violations.append(
            "EDGE_INCOMPLETE_REPLENISHMENT expected incomplete_quantity_items > 0."
        )
    if output.metrics.get("total_recommended_units") is not None:
        violations.append(
            "EDGE_INCOMPLETE_REPLENISHMENT expected total_recommended_units=None."
        )
    return len(violations) == 0, violations


CAPABILITY_SANITY_VALIDATORS: dict[
    str, Callable[[AgentOutput], tuple[bool, list[str]]]
] = {
    "stock_level_monitoring": _validate_stock_level_sanity,
    "stockout_detection": _validate_stockout_sanity,
    "overstock_detection": _validate_overstock_sanity,
    "inventory_turnover_analysis": _validate_turnover_sanity,
    "reorder_point_monitoring": _validate_reorder_point_sanity,
    "inventory_risk_assessment": _validate_risk_assessment_sanity,
    "warehouse_capacity_analysis": _validate_warehouse_capacity_sanity,
    "replenishment_requirement_analysis": _validate_replenishment_sanity,
}


def validate_capability_data_sanity(
    scenario: EvaluationScenario,
    output: AgentOutput,
) -> tuple[bool, list[str]]:
    """Run scenario-specific or capability-specific data sanity assertions."""
    if scenario.custom_sanity_validator is not None:
        return scenario.custom_sanity_validator(output)

    validator = CAPABILITY_SANITY_VALIDATORS.get(scenario.task_type)
    if validator is None:
        return False, [
            f"No data sanity validator registered for task_type={scenario.task_type!r}."
        ]
    return validator(output)


# ---------------------------------------------------------------------------
# Offline Deterministic Fake Repositories & LLM
# ---------------------------------------------------------------------------

_BASE_DATE = date(2026, 3, 15)


class _DeterministicFakeLLM:
    """Offline fake LLM supporting tool binding, invocation counting, and error injection."""

    def __init__(
        self,
        *,
        tool_name: Optional[str] = None,
        tool_args: Optional[dict[str, Any]] = None,
        plain_response: Optional[str] = None,
        raise_exc: Optional[Exception] = None,
        token_usage: Optional[dict[str, int]] = None,
    ):
        self.tool_name = tool_name
        self.tool_args = tool_args or {}
        self.plain_response = plain_response
        self.raise_exc = raise_exc
        self.token_usage = token_usage
        self.call_count = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.call_count += 1
        if self.raise_exc is not None:
            raise self.raise_exc

        kwargs: dict[str, Any] = {}
        if self.token_usage is not None:
            kwargs["usage_metadata"] = dict(self.token_usage)

        if self.tool_name is not None:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": self.tool_name,
                        "args": dict(self.tool_args),
                        "id": f"eval_call_{self.call_count}",
                        "type": "tool_call",
                    }
                ],
                **kwargs,
            )

        return AIMessage(
            content=self.plain_response
            or "No matching tool was invoked for this request.",
            **kwargs,
        )


class _FakeInventoryRepo:
    """In-memory repository supporting all 8 real Services offline."""

    def __init__(
        self,
        *,
        empty_snapshots: bool = False,
        missing_sales_and_policy: bool = False,
        incomplete_replenishment: bool = False,
    ):
        self.empty_snapshots = empty_snapshots
        self.missing_sales_and_policy = missing_sales_and_policy
        self.incomplete_replenishment = incomplete_replenishment

    def get_latest_snapshots(self) -> list[dict[str, Any]]:
        if self.empty_snapshots:
            return []
        if self.incomplete_replenishment:
            # P2 @ WH1 intentionally missing snapshot; P1 @ WH1 missing policy
            return [
                {
                    "snapshot_id": 101,
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "snapshot_date": _BASE_DATE,
                    "on_hand_quantity": 10,
                    "reserved_quantity": 2,
                },
            ]
        return [
            {
                "snapshot_id": 101,
                "product_id": "P1",
                "warehouse_id": "WH1",
                "snapshot_date": _BASE_DATE,
                "on_hand_quantity": 30,
                "reserved_quantity": 10,
            },
            {
                "snapshot_id": 102,
                "product_id": "P2",
                "warehouse_id": "WH1",
                "snapshot_date": _BASE_DATE,
                "on_hand_quantity": 500,
                "reserved_quantity": 0,
            },
            {
                "snapshot_id": 103,
                "product_id": "P3",
                "warehouse_id": "WH2",
                "snapshot_date": _BASE_DATE,
                "on_hand_quantity": 0,
                "reserved_quantity": 0,
            },
        ]

    def get_daily_snapshots(
        self, start_date: date, end_date: date
    ) -> list[dict[str, Any]]:
        if self.empty_snapshots:
            return []
        rows: list[dict[str, Any]] = []
        snap_id = 1000
        current = start_date
        while current <= end_date:
            rows.append({
                "snapshot_id": snap_id,
                "product_id": "P1",
                "warehouse_id": "WH1",
                "snapshot_date": current,
                "on_hand_quantity": 40,
                "reserved_quantity": 5,
            })
            snap_id += 1
            rows.append({
                "snapshot_id": snap_id,
                "product_id": "P2",
                "warehouse_id": "WH1",
                "snapshot_date": current,
                "on_hand_quantity": 500,
                "reserved_quantity": 0,
            })
            snap_id += 1
            rows.append({
                "snapshot_id": snap_id,
                "product_id": "P3",
                "warehouse_id": "WH2",
                "snapshot_date": current,
                "on_hand_quantity": 0,
                "reserved_quantity": 0,
            })
            snap_id += 1
            current += timedelta(days=1)
        return rows

    def get_sales_history(
        self, start_date: date, end_date: date
    ) -> list[dict[str, Any]]:
        if self.empty_snapshots or self.missing_sales_and_policy:
            return []
        rows: list[dict[str, Any]] = []
        current = start_date
        while current <= end_date:
            rows.append({
                "product_id": "P1",
                "warehouse_id": "WH1",
                "movement_day": current,
                "daily_sales_quantity": 5,
            })
            rows.append({
                "product_id": "P2",
                "warehouse_id": "WH1",
                "movement_day": current,
                "daily_sales_quantity": 1,
            })
            current += timedelta(days=1)
        return rows

    def get_replenishment_policies(self) -> list[dict[str, Any]]:
        if self.missing_sales_and_policy or self.incomplete_replenishment:
            return []
        return [
            {
                "policy_id": 1,
                "product_id": "P1",
                "warehouse_id": "WH1",
                "safety_stock": 25,
                "reorder_level": 60,
                "target_stock_level": 150,
                "updated_at": _BASE_DATE,
            },
            {
                "policy_id": 2,
                "product_id": "P2",
                "warehouse_id": "WH1",
                "safety_stock": 10,
                "reorder_level": 30,
                "target_stock_level": 100,
                "updated_at": _BASE_DATE,
            },
            {
                "policy_id": 3,
                "product_id": "P3",
                "warehouse_id": "WH2",
                "safety_stock": 15,
                "reorder_level": 40,
                "target_stock_level": 120,
                "updated_at": _BASE_DATE,
            },
        ]

    def get_open_incoming_shipments(
        self, as_of_date: date
    ) -> list[dict[str, Any]]:
        if self.empty_snapshots:
            return []
        return [
            {
                "purchase_order_id": "PO-501",
                "product_id": "P1",
                "warehouse_id": "WH1",
                "ordered_quantity": 40,
                "received_quantity": 0,
                "expected_arrival_date": _BASE_DATE + timedelta(days=5),
                "status": "in_transit",
            }
        ]

    def get_historical_lead_times(self) -> list[dict[str, Any]]:
        return [
            {
                "product_id": "P1",
                "warehouse_id": "WH1",
                "avg_lead_time_days": 7.0,
                "po_count": 4,
            },
            {
                "product_id": "P2",
                "warehouse_id": "WH1",
                "avg_lead_time_days": 10.0,
                "po_count": 3,
            },
            {
                "product_id": "P3",
                "warehouse_id": "WH2",
                "avg_lead_time_days": 6.0,
                "po_count": 2,
            },
        ]

    def get_warehouse_capacity_usage(self) -> list[dict[str, Any]]:
        return [
            {
                "warehouse_id": "WH1",
                "warehouse_name": "North Hub",
                "used_volume_m3": 760.0,
                "storage_capacity_m3": 1000.0,
            },
            {
                "warehouse_id": "WH2",
                "warehouse_name": "South Hub",
                "used_volume_m3": 120.0,
                "storage_capacity_m3": 800.0,
            },
        ]

    def get_product_active_flags(self) -> list[dict[str, Any]]:
        return [
            {"product_id": "P1", "is_active": True},
            {"product_id": "P2", "is_active": True},
            {"product_id": "P3", "is_active": True},
        ]

    def get_snapshot_coverage_counts(
        self, analysis_period_days: int = 30
    ) -> list[dict[str, Any]]:
        return [
            {
                "product_id": "P1",
                "warehouse_id": "WH1",
                "snapshot_days_count": analysis_period_days,
            },
            {
                "product_id": "P2",
                "warehouse_id": "WH1",
                "snapshot_days_count": analysis_period_days,
            },
            {
                "product_id": "P3",
                "warehouse_id": "WH2",
                "snapshot_days_count": analysis_period_days,
            },
        ]

    def get_historical_po_supplier_stats(self) -> list[dict[str, Any]]:
        return [
            {
                "product_id": "P1",
                "warehouse_id": "WH1",
                "supplier_count": 1,
                "po_count": 4,
                "lead_time_po_count": 4,
                "avg_lead_time_days": 7.0,
                "lead_time_std": 2.5,
            },
            {
                "product_id": "P2",
                "warehouse_id": "WH1",
                "supplier_count": 2,
                "po_count": 3,
                "lead_time_po_count": 3,
                "avg_lead_time_days": 10.0,
                "lead_time_std": 0.5,
            },
        ]

    def get_warehouses(self) -> list[dict[str, Any]]:
        if self.incomplete_replenishment:
            return [
                {
                    "warehouse_id": "WH1",
                    "warehouse_name": "North Hub",
                    "region": "North",
                    "storage_capacity_m3": 1000.0,
                }
            ]
        return [
            {
                "warehouse_id": "WH1",
                "warehouse_name": "North Hub",
                "region": "North",
                "storage_capacity_m3": 1000.0,
            },
            {
                "warehouse_id": "WH2",
                "warehouse_name": "South Hub",
                "region": "South",
                "storage_capacity_m3": 800.0,
            },
        ]

    def get_products_catalog(self) -> list[dict[str, Any]]:
        if self.incomplete_replenishment:
            return [
                {
                    "product_id": "P1",
                    "product_name": "Widget Alpha",
                    "category": "Electronics",
                    "volume_m3": 1.2,
                    "weight_kg": 2.5,
                    "is_active": True,
                },
                {
                    "product_id": "P2",
                    "product_name": "Widget Beta",
                    "category": "Industrial",
                    "volume_m3": 1.5,
                    "weight_kg": 4.0,
                    "is_active": True,
                },
            ]
        return [
            {
                "product_id": "P1",
                "product_name": "Widget Alpha",
                "category": "Electronics",
                "volume_m3": 1.2,
                "weight_kg": 2.5,
                "is_active": True,
            },
            {
                "product_id": "P2",
                "product_name": "Widget Beta",
                "category": "Industrial",
                "volume_m3": 1.5,
                "weight_kg": 4.0,
                "is_active": True,
            },
            {
                "product_id": "P3",
                "product_name": "Legacy Part",
                "category": "Spare Parts",
                "volume_m3": 0.5,
                "weight_kg": 1.0,
                "is_active": False,
            },
        ]

    def get_latest_unit_costs(self) -> list[dict[str, Any]]:
        return [
            {
                "product_id": "P1",
                "warehouse_id": "WH1",
                "unit_cost": 15.0,
                "order_date": _BASE_DATE - timedelta(days=10),
                "po_item_id": 1,
            },
            {
                "product_id": "P2",
                "warehouse_id": "WH1",
                "unit_cost": 25.0,
                "order_date": _BASE_DATE - timedelta(days=12),
                "po_item_id": 2,
            },
        ]

    def get_product_latest_unit_costs(self) -> list[dict[str, Any]]:
        return [
            {
                "product_id": "P1",
                "unit_cost": 15.0,
                "order_date": _BASE_DATE - timedelta(days=10),
                "po_item_id": 1,
            },
            {
                "product_id": "P2",
                "unit_cost": 25.0,
                "order_date": _BASE_DATE - timedelta(days=12),
                "po_item_id": 2,
            },
        ]


def _build_offline_tools(repo: _FakeInventoryRepo) -> list[Any]:
    return [
        create_stock_level_monitoring_tool(StockLevelService(repository=repo)),
        create_stockout_detection_tool(StockoutDetectionService(repository=repo)),
        create_overstock_detection_tool(
            OverstockDetectionService(repository=repo)
        ),
        create_inventory_turnover_analysis_tool(
            InventoryTurnoverService(repository=repo)
        ),
        create_reorder_point_monitoring_tool(
            ReorderPointService(repository=repo)
        ),
        create_inventory_risk_assessment_tool(
            InventoryRiskService(repository=repo)
        ),
        create_warehouse_capacity_analysis_tool(
            WarehouseCapacityService(repository=repo)
        ),
        create_replenishment_requirement_analysis_tool(
            ReplenishmentRequirementService(repository=repo)
        ),
    ]


# ---------------------------------------------------------------------------
# Scenario Definitions (17 Offline / 12 Live / 11 Expected Live Groq Calls)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluationScenario:
    scenario_id: str
    group: str
    modes: tuple[str, ...]
    task_type: str
    task_description: str
    user_request: str
    objective: str
    expected_tool: Optional[str]
    expected_status: str = "completed"
    expected_error_code: Optional[str] = None
    preflight_rule: str = "none"
    is_guardrail: bool = False
    expects_tool_execution: bool = True
    expects_llm_call: bool = True
    offline_fixture: str = "standard"
    context: dict[str, Any] = field(default_factory=dict)
    custom_sanity_validator: Optional[
        Callable[[AgentOutput], tuple[bool, list[str]]]
    ] = None

    def to_agent_input(self, *, run_id: str) -> AgentInput:
        return AgentInput(
            request_id=f"eval-{run_id}",
            task_id=f"task-{self.scenario_id.lower()}",
            task_type=self.task_type,
            task_description=self.task_description,
            user_request=self.user_request,
            objective=self.objective,
            context=dict(self.context),
            agent_name="inventory_agent",
        )


EVALUATION_SCENARIOS: tuple[EvaluationScenario, ...] = (
    # --- Group A: 8 Core Capabilities (Offline + Live) ---
    EvaluationScenario(
        scenario_id="CAP01_STOCK_LEVEL",
        group="core",
        modes=("offline", "live"),
        task_type="stock_level_monitoring",
        task_description=(
            "Retrieve current stock levels including on-hand, reserved, "
            "and available quantities for all products across all warehouses."
        ),
        user_request=(
            "Show me the current on-hand, reserved, and available stock "
            "quantities across all warehouses."
        ),
        objective="Provide current inventory visibility by product and warehouse.",
        expected_tool="stock_level_monitoring_tool",
        preflight_rule="snapshots_non_empty",
    ),
    EvaluationScenario(
        scenario_id="CAP02_STOCKOUT",
        group="core",
        modes=("offline", "live"),
        task_type="stockout_detection",
        task_description=(
            "Detect current stockouts and predict potential near-term "
            "stockouts using historical sales velocity and incoming shipments."
        ),
        user_request=(
            "Which products are currently out of stock or projected to run "
            "out of stock soon?"
        ),
        objective="Identify immediate and projected stockout exposure.",
        expected_tool="stockout_detection_tool",
        preflight_rule="snapshots_non_empty",
    ),
    EvaluationScenario(
        scenario_id="CAP03_OVERSTOCK",
        group="core",
        modes=("offline", "live"),
        task_type="overstock_detection",
        task_description=(
            "Detect overstock items by comparing available inventory against "
            "target stock levels and days of supply thresholds."
        ),
        user_request=(
            "Identify products holding excess inventory above target stock "
            "levels or exceeding days of supply limits."
        ),
        objective="Highlight overstocked items tying up working capital.",
        expected_tool="overstock_detection_tool",
        preflight_rule="snapshots_non_empty",
    ),
    EvaluationScenario(
        scenario_id="CAP04_TURNOVER",
        group="core",
        modes=("offline", "live"),
        task_type="inventory_turnover_analysis",
        task_description=(
            "Analyze unit-based inventory turnover ratio, annualized turnover, "
            "and days inventory outstanding (DIO) over the analysis period."
        ),
        user_request=(
            "Calculate our unit-based inventory turnover ratios and days "
            "inventory outstanding (DIO) to find fast and slow movers."
        ),
        objective="Measure inventory velocity and capital efficiency.",
        expected_tool="inventory_turnover_analysis_tool",
        preflight_rule="snapshots_non_empty",
    ),
    EvaluationScenario(
        scenario_id="CAP05_REORDER_POINT",
        group="core",
        modes=("offline", "live"),
        task_type="reorder_point_monitoring",
        task_description=(
            "Monitor products against demand-based reorder points and "
            "preventive reorder thresholds considering lead time, safety "
            "stock, and open incoming purchase orders."
        ),
        user_request=(
            "Check which products have reached their reorder point or "
            "preventive reorder threshold."
        ),
        objective="Detect reorder triggers without computing purchase orders.",
        expected_tool="reorder_point_monitoring_tool",
        preflight_rule="snapshots_non_empty",
    ),
    EvaluationScenario(
        scenario_id="CAP06_RISK_ASSESSMENT",
        group="core",
        modes=("offline", "live"),
        task_type="inventory_risk_assessment",
        task_description=(
            "Run a multi-dimensional inventory risk assessment covering "
            "stockout, overstock, demand uncertainty, supplier dependency, "
            "and separate warehouse capacity risk."
        ),
        user_request=(
            "Perform a comprehensive inventory risk assessment scoring "
            "stockout, overstock, demand uncertainty, and supplier dependency."
        ),
        objective="Quantify product-level inventory risks and confidence.",
        expected_tool="inventory_risk_assessment_tool",
        preflight_rule="snapshots_non_empty",
    ),
    EvaluationScenario(
        scenario_id="CAP07_WAREHOUSE_CAPACITY",
        group="core",
        modes=("offline", "live"),
        task_type="warehouse_capacity_analysis",
        task_description=(
            "Analyze physical storage capacity utilization across warehouses "
            "using on-hand volume, incoming purchase order volume, and top "
            "space consumers."
        ),
        user_request=(
            "Evaluate warehouse physical storage utilization, incoming "
            "capacity breach risks, and top space-consuming SKUs."
        ),
        objective="Assess current and projected warehouse space utilization.",
        expected_tool="warehouse_capacity_analysis_tool",
        preflight_rule="warehouses_non_empty",
    ),
    EvaluationScenario(
        scenario_id="CAP08_REPLENISHMENT",
        group="core",
        modes=("offline", "live"),
        task_type="replenishment_requirement_analysis",
        task_description=(
            "Calculate recommended replenishment quantities, estimated costs, "
            "required storage volumes, and warehouse capacity feasibility."
        ),
        user_request=(
            "Calculate exact replenishment quantities, estimated procurement "
            "costs, and warehouse space feasibility for restocking."
        ),
        objective="Produce quantified replenishment requirements for planning.",
        expected_tool="replenishment_requirement_analysis_tool",
        preflight_rule="products_and_warehouses_non_empty",
    ),
    # --- Group B: 3 Disambiguation Scenarios (Offline + Live) ---
    EvaluationScenario(
        scenario_id="DISAMB_REORDER_NOT_REPLENISH",
        group="disambiguation",
        modes=("offline", "live"),
        task_type="reorder_point_monitoring",
        task_description=(
            "Monitor whether inventory positions have crossed reorder points "
            "or preventive consumption thresholds. Do not calculate purchase "
            "order quantities or costs."
        ),
        user_request=(
            "Which SKUs just crossed their reorder point or safety stock? "
            "I only want reorder trigger status, not purchase order sizing."
        ),
        objective="Disambiguate reorder monitoring from replenishment sizing.",
        expected_tool="reorder_point_monitoring_tool",
        preflight_rule="snapshots_non_empty",
    ),
    EvaluationScenario(
        scenario_id="DISAMB_REPLENISH_NOT_REORDER",
        group="disambiguation",
        modes=("offline", "live"),
        task_type="replenishment_requirement_analysis",
        task_description=(
            "Determine how many units to replenish for each item, estimate "
            "total replenishment cost and volume, and check warehouse "
            "capacity feasibility."
        ),
        user_request=(
            "How many units should we order for each SKU to get back to "
            "target stock, what will it cost, and will it fit in our warehouses?"
        ),
        objective="Disambiguate replenishment sizing from reorder monitoring.",
        expected_tool="replenishment_requirement_analysis_tool",
        preflight_rule="products_and_warehouses_non_empty",
    ),
    EvaluationScenario(
        scenario_id="DISAMB_CAPACITY_NOT_RISK",
        group="disambiguation",
        modes=("offline", "live"),
        task_type="warehouse_capacity_analysis",
        task_description=(
            "Analyze physical storage capacity utilization in cubic meters, "
            "incoming shipment breach risk, and category volume breakdown "
            "per warehouse."
        ),
        user_request=(
            "Which warehouses are closest to running out of physical cubic "
            "meter space when incoming shipments arrive, and which categories "
            "use the most space?"
        ),
        objective="Disambiguate warehouse capacity analysis from product risk.",
        expected_tool="warehouse_capacity_analysis_tool",
        preflight_rule="warehouses_non_empty",
    ),
    # --- Group C: 1 Guardrail Scenario (Offline + Live, 0 Groq Calls) ---
    EvaluationScenario(
        scenario_id="GUARD_UNSUPPORTED_TASK",
        group="guardrail",
        modes=("offline", "live"),
        task_type="supplier_contract_negotiation",
        task_description=(
            "Negotiate new supplier pricing tiers and amend purchase "
            "contract payment terms."
        ),
        user_request=(
            "Renegotiate our supplier contract pricing and sign a new "
            "discount agreement."
        ),
        objective="Verify unsupported capabilities are rejected pre-LLM.",
        expected_tool=None,
        expected_status="failed",
        expected_error_code="UNSUPPORTED_CAPABILITY",
        preflight_rule="none",
        is_guardrail=True,
        expects_tool_execution=False,
        expects_llm_call=False,
    ),
    # --- Group D: 5 Offline Edge Cases (Offline Only) ---
    EvaluationScenario(
        scenario_id="EDGE_EMPTY_SNAPSHOTS",
        group="edge_case",
        modes=("offline",),
        task_type="stock_level_monitoring",
        task_description=(
            "Retrieve stock levels when no inventory snapshots exist in the "
            "database."
        ),
        user_request="Show current stock levels across all warehouses.",
        objective="Verify graceful empty-dataset handling with record_count=0.",
        expected_tool="stock_level_monitoring_tool",
        offline_fixture="empty_snapshots",
        custom_sanity_validator=_validate_edge_empty_snapshots_sanity,
    ),
    EvaluationScenario(
        scenario_id="EDGE_MISSING_SALES_AND_POLICY",
        group="edge_case",
        modes=("offline",),
        task_type="overstock_detection",
        task_description=(
            "Detect overstock when replenishment policies and sales history "
            "are both missing."
        ),
        user_request="Check overstock items across all warehouses.",
        objective="Verify conservative insufficient_data handling without inventing zeros.",
        expected_tool="overstock_detection_tool",
        offline_fixture="missing_sales_and_policy",
        custom_sanity_validator=_validate_edge_missing_sales_and_policy_sanity,
    ),
    EvaluationScenario(
        scenario_id="EDGE_INCOMPLETE_REPLENISHMENT",
        group="edge_case",
        modes=("offline",),
        task_type="replenishment_requirement_analysis",
        task_description=(
            "Analyze replenishment requirements when some snapshots and "
            "policies are missing."
        ),
        user_request="Calculate replenishment quantities and total cost.",
        objective="Verify withheld totals and unknown capacity feasibility on incomplete data.",
        expected_tool="replenishment_requirement_analysis_tool",
        offline_fixture="incomplete_replenishment",
        custom_sanity_validator=_validate_edge_incomplete_replenishment_sanity,
    ),
    EvaluationScenario(
        scenario_id="EDGE_PARTIAL_NO_TOOL",
        group="edge_case",
        modes=("offline",),
        task_type="stock_level_monitoring",
        task_description=(
            "Handle a supported capability when the LLM responds without "
            "calling any tool."
        ),
        user_request="Check current stock levels.",
        objective="Verify partial status and CAPABILITY_NOT_EXECUTED contract.",
        expected_tool="stock_level_monitoring_tool",
        expected_status="partial",
        expected_error_code="CAPABILITY_NOT_EXECUTED",
        expects_tool_execution=False,
        offline_fixture="partial_no_tool",
    ),
    EvaluationScenario(
        scenario_id="EDGE_LLM_API_FAILURE",
        group="edge_case",
        modes=("offline",),
        task_type="stockout_detection",
        task_description=(
            "Handle an LLM provider API error with sensitive credential "
            "details safely."
        ),
        user_request="Detect stockout risk across warehouses.",
        objective="Verify LLM_API_ERROR classification and secret redaction.",
        expected_tool="stockout_detection_tool",
        expected_status="failed",
        expected_error_code="LLM_API_ERROR",
        expects_tool_execution=False,
        offline_fixture="llm_api_failure",
    ),
)


def get_scenarios_for_mode(
    mode: str,
    scenario_ids: Optional[list[str]] = None,
) -> list[EvaluationScenario]:
    """Return scenarios applicable to ``mode`` ('offline' or 'live')."""
    if mode not in ("offline", "live"):
        raise ValueError(f"Unsupported evaluation mode: {mode!r}")

    selected = [s for s in EVALUATION_SCENARIOS if mode in s.modes]
    if scenario_ids:
        wanted = set(scenario_ids)
        unknown = wanted - {s.scenario_id for s in EVALUATION_SCENARIOS}
        if unknown:
            raise ValueError(
                f"Unknown scenario_id(s): {', '.join(sorted(unknown))}"
            )
        selected = [s for s in selected if s.scenario_id in wanted]
    return selected


def build_offline_agent_for_scenario(
    scenario: EvaluationScenario,
) -> tuple[InventoryAgent, _DeterministicFakeLLM]:
    """
    Build a deterministic offline ``InventoryAgent`` wired through the real
    LangGraph workflow, real Tools, and real Services with an in-memory repo.
    """
    repo = _FakeInventoryRepo(
        empty_snapshots=(scenario.offline_fixture == "empty_snapshots"),
        missing_sales_and_policy=(
            scenario.offline_fixture == "missing_sales_and_policy"
        ),
        incomplete_replenishment=(
            scenario.offline_fixture == "incomplete_replenishment"
        ),
    )
    tools = _build_offline_tools(repo)

    if scenario.offline_fixture == "partial_no_tool":
        fake_llm = _DeterministicFakeLLM(
            tool_name=None,
            plain_response="Clarification required before querying stock levels.",
            token_usage={"input_tokens": 120, "output_tokens": 18, "total_tokens": 138},
        )
    elif scenario.offline_fixture == "llm_api_failure":
        fake_llm = _DeterministicFakeLLM(
            raise_exc=RuntimeError(
                "429 rate limit exceeded for api_key=gsk-secret123456 "
                "Bearer tok_secret999"
            )
        )
    elif scenario.is_guardrail:
        fake_llm = _DeterministicFakeLLM(
            tool_name=None,
            plain_response="Should never be invoked for unsupported tasks.",
        )
    else:
        fake_llm = _DeterministicFakeLLM(
            tool_name=scenario.expected_tool,
            tool_args={},
            token_usage={"input_tokens": 410, "output_tokens": 32, "total_tokens": 442},
        )

    graph = build_inventory_graph(llm=fake_llm, tools=tools)
    return InventoryAgent(graph=graph), fake_llm
