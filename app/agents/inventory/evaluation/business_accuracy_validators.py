"""
Phase 2 Business Accuracy Evaluation — Layer C: Independent Validators.

Implements:
- Stage 1: Self-contained record schema validation (``validate_record_schema``).
- Stage 2: Exact-value comparison strictly for ``EXACT_VALUE_VALIDATED``
  capability ``data`` payload leaf fields (``validate_exact_field_values``).
- Explicit static field-classification registry covering 100% of capability
  ``data`` payload leaf paths (Option A: 369 leaves; Option B: 2,459 leaves
  = 2,297 exact-value + 162 schema-only; 0 unclassified).
- Independent outer ``AgentOutput`` Contract Validity validation over the 11
  outer envelope fields (excluded from payload leaf-field totals).
- Five-dimension validation (A: data_accuracy, B: business_rule_compliance,
  C: risk_assessment_accuracy, D: recommendation_validity with 8-point
  bidirectional semantic checks, E: business_decision_consistency) and
  per-subcase validation across all 113 unique subcases.

STRICT LAYER SEPARATION:
- This module MUST NEVER import production Services, Repositories, Tools,
  InventoryAgent, build_inventory_graph, or get_db_engine.
- This module MUST NEVER import ``unittest`` (doing so disables JSONL logging).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Optional

from app.contracts.agent_output import (
    AgentError,
    AgentOutput,
    Finding,
    Recommendation,
)
from app.agents.inventory.evaluation.business_accuracy_scenarios import (
    BusinessAccuracyExecution,
    CANONICAL_RECOMMENDATIONS,
    CAPABILITY_PRIMARY_LIST_KEY,
    CAPABILITY_SUMMARY_LIST_KEY,
    SubcaseSpec,
)


EXACT_VALUE_VALIDATED = "EXACT_VALUE_VALIDATED"
SCHEMA_ONLY_VALIDATED = "SCHEMA_ONLY_VALIDATED"

FLOAT_TOLERANCE = 1e-6

OUTER_AGENT_OUTPUT_ENVELOPE_FIELDS: tuple[str, ...] = (
    "request_id",
    "task_id",
    "agent_name",
    "status",
    "summary",
    "metrics",
    "findings",
    "risks",
    "recommendations",
    "assumptions",
    "errors",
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

_NUMBER_TYPES = (int, float)


@dataclass(frozen=True)
class FieldSchemaSpec:
    """Type, nullability, and validation classification for one leaf field."""

    expected_types: tuple[type, ...]
    allow_none: bool
    classification: str  # EXACT_VALUE_VALIDATED or SCHEMA_ONLY_VALIDATED
    item_type: Optional[type] = None  # For list[str] etc.

    def describe_schema(self) -> str:
        names = " | ".join(t.__name__ for t in self.expected_types)
        if self.item_type is not None:
            names = f"{names}[{self.item_type.__name__}]"
        if self.allow_none:
            names = f"{names} | None"
        return names


def _ex(
    types: type | tuple[type, ...],
    *,
    allow_none: bool = False,
    item_type: Optional[type] = None,
) -> FieldSchemaSpec:
    t_tuple = types if isinstance(types, tuple) else (types,)
    return FieldSchemaSpec(
        expected_types=t_tuple,
        allow_none=allow_none,
        classification=EXACT_VALUE_VALIDATED,
        item_type=item_type,
    )


def _so(
    types: type | tuple[type, ...],
    *,
    allow_none: bool = False,
    item_type: Optional[type] = None,
) -> FieldSchemaSpec:
    t_tuple = types if isinstance(types, tuple) else (types,)
    return FieldSchemaSpec(
        expected_types=t_tuple,
        allow_none=allow_none,
        classification=SCHEMA_ONLY_VALIDATED,
        item_type=item_type,
    )


# ---------------------------------------------------------------------------
# Complete Self-Contained Record Schemas & Field Classifications (Caps 1-8)
# ---------------------------------------------------------------------------

PRIMARY_RECORD_SCHEMAS: dict[str, dict[str, FieldSchemaSpec]] = {
    "stock_level_monitoring": {
        "product_id": _ex(str),
        "warehouse_id": _ex(str),
        "snapshot_date": _ex(str, allow_none=True),
        "on_hand_quantity": _ex(_NUMBER_TYPES),
        "reserved_quantity": _ex(_NUMBER_TYPES),
        "available_quantity": _ex(_NUMBER_TYPES),
    },
    "stockout_detection": {
        "product_id": _ex(str),
        "warehouse_id": _ex(str),
        "as_of_date": _ex(str, allow_none=True),
        "on_hand_quantity": _ex(_NUMBER_TYPES),
        "reserved_quantity": _ex(_NUMBER_TYPES),
        "available_quantity": _ex(_NUMBER_TYPES),
        "average_daily_demand": _ex(_NUMBER_TYPES, allow_none=True),
        "days_of_inventory_remaining": _ex(_NUMBER_TYPES, allow_none=True),
        "projected_stockout_date": _ex(str, allow_none=True),
        "status": _ex(str),
        "incoming_quantity": _ex(_NUMBER_TYPES),
    },
    "overstock_detection": {
        "product_id": _ex(str),
        "warehouse_id": _ex(str),
        "as_of_date": _ex(str, allow_none=True),
        "on_hand_quantity": _ex(_NUMBER_TYPES),
        "reserved_quantity": _ex(_NUMBER_TYPES),
        "available_quantity": _ex(_NUMBER_TYPES),
        "target_stock_level": _ex(_NUMBER_TYPES, allow_none=True),
        "excess_over_target": _ex(_NUMBER_TYPES, allow_none=True),
        "average_daily_demand": _ex(_NUMBER_TYPES, allow_none=True),
        "days_of_supply": _ex(_NUMBER_TYPES, allow_none=True),
        "status": _ex(str),
        "overstock_reason": _ex(str, allow_none=True),
    },
    "inventory_turnover_analysis": {
        "product_id": _ex(str),
        "warehouse_id": _ex(str),
        "as_of_date": _ex(str, allow_none=True),
        "analysis_period_days": _ex(int),
        "snapshot_days_count": _ex(int),
        "average_inventory": _ex(_NUMBER_TYPES, allow_none=True),
        "units_sold": _ex(_NUMBER_TYPES, allow_none=True),
        "period_turnover_ratio": _ex(_NUMBER_TYPES, allow_none=True),
        "annualized_turnover_ratio": _ex(_NUMBER_TYPES, allow_none=True),
        "days_inventory_outstanding": _ex(_NUMBER_TYPES, allow_none=True),
        "status": _ex(str),
        "insufficient_data_reason": _ex(str, allow_none=True),
    },
    "reorder_point_monitoring": {
        "product_id": _ex(str),
        "warehouse_id": _ex(str),
        "as_of_date": _ex(str, allow_none=True),
        "on_hand_quantity": _ex(_NUMBER_TYPES),
        "reserved_quantity": _ex(_NUMBER_TYPES),
        "available_quantity": _ex(_NUMBER_TYPES),
        "incoming_quantity": _ex(_NUMBER_TYPES),
        "inventory_position": _ex(_NUMBER_TYPES),
        "safety_stock": _ex(_NUMBER_TYPES, allow_none=True),
        "configured_reorder_level": _so(_NUMBER_TYPES, allow_none=True),
        "target_stock_level": _ex(_NUMBER_TYPES, allow_none=True),
        "average_daily_demand": _ex(_NUMBER_TYPES, allow_none=True),
        "demand_classification": _ex(str),
        "lead_time_days": _ex(float, allow_none=True),
        "lead_time_source": _ex(str, allow_none=True),
        "calculated_reorder_point": _ex(float, allow_none=True),
        "preventive_reorder_threshold": _ex(float, allow_none=True),
        "effective_reorder_point": _ex(float, allow_none=True),
        "status": _ex(str),
        "insufficient_data_reason": _ex(str, allow_none=True),
    },
    "inventory_risk_assessment": {
        "product_id": _ex(str),
        "warehouse_id": _ex(str),
        "as_of_date": _ex(str, allow_none=True),
        "available_quantity": _ex(_NUMBER_TYPES),
        "stockout_risk_score": _ex(int, allow_none=True),
        "overstock_risk_score": _ex(int, allow_none=True),
        "demand_uncertainty_score": _ex(int, allow_none=True),
        "supplier_dependency_score": _ex(int, allow_none=True),
        "warehouse_capacity_score": _ex(int, allow_none=True),
        "weighted_risk_score": _ex(float, allow_none=True),
        "overall_risk_score": _ex(float, allow_none=True),
        "critical_dimension_detected": _ex(bool),
        "critical_floor_applied": _ex(bool),
        "status": _ex(str),
        "primary_risk_driver": _ex(str, allow_none=True),
        "data_confidence": _ex(float),
        "confidence_level": _ex(str),
        "missing_dimensions": _ex(list, item_type=str),
        # Parent container `risk_factors` validated structurally; its 10 leaves below
    },
    "warehouse_capacity_analysis": {
        "warehouse_id": _ex(str),
        "warehouse_name": _so(str, allow_none=True),
        "region": _so(str, allow_none=True),
        "as_of_date": _ex(str, allow_none=True),
        "storage_capacity_m3": _ex(float, allow_none=True),
        "stocked_sku_count": _ex(int),
        "total_on_hand_units": _ex(int),
        "total_reserved_units": _ex(int),
        "used_volume_m3": _ex(float, allow_none=True),
        "reserved_volume_m3": _ex(float, allow_none=True),
        "available_capacity_m3": _ex(float, allow_none=True),
        "overflow_volume_m3": _ex(float, allow_none=True),
        "current_utilization_pct": _ex(float, allow_none=True),
        "status": _ex(str),
        "incoming_units": _ex(int),
        "incoming_volume_m3": _ex(float, allow_none=True),
        "projected_used_volume_m3": _ex(float, allow_none=True),
        "projected_available_capacity_m3": _ex(float, allow_none=True),
        "projected_overflow_volume_m3": _ex(float, allow_none=True),
        "projected_utilization_pct": _ex(float, allow_none=True),
        "projected_status": _ex(str),
        "incoming_breach_risk": _ex(bool, allow_none=True),
        "current_data_complete": _ex(bool),
        "incoming_volume_complete": _ex(bool),
        "projected_data_complete": _ex(bool),
        "insufficient_data_reason": _ex(str, allow_none=True),
        # Collections `top_space_consumers` and `category_volume_breakdown`
        # handled explicitly below with zero double-counting.
    },
    "replenishment_requirement_analysis": {
        "product_id": _ex(str),
        "product_name": _so(str, allow_none=True),
        "category": _so(str, allow_none=True),
        "warehouse_id": _ex(str),
        "snapshot_date": _ex(str, allow_none=True),
        "analysis_as_of_date": _ex(str, allow_none=True),
        "is_stale_snapshot": _ex(bool, allow_none=True),
        "snapshot_age_days": _ex(int, allow_none=True),
        "on_hand_quantity": _ex(_NUMBER_TYPES, allow_none=True),
        "reserved_quantity": _ex(_NUMBER_TYPES, allow_none=True),
        "available_quantity": _ex(_NUMBER_TYPES, allow_none=True),
        "incoming_quantity": _ex(_NUMBER_TYPES),
        "inventory_position": _ex(_NUMBER_TYPES, allow_none=True),
        "safety_stock": _ex(_NUMBER_TYPES, allow_none=True),
        "configured_reorder_level": _so(_NUMBER_TYPES, allow_none=True),
        "target_stock_level": _ex(_NUMBER_TYPES, allow_none=True),
        "average_daily_demand": _ex(_NUMBER_TYPES, allow_none=True),
        "demand_classification": _ex(str),
        "lead_time_days": _ex(float, allow_none=True),
        "lead_time_source": _ex(str, allow_none=True),
        "calculated_reorder_point": _ex(float, allow_none=True),
        "preventive_reorder_threshold": _ex(float, allow_none=True),
        "effective_reorder_point": _ex(float, allow_none=True),
        "replenishment_required": _ex(bool, allow_none=True),
        "recommended_replenishment_quantity": _ex(int, allow_none=True),
        "quantity_complete": _ex(bool),
        "unit_cost": _ex(float, allow_none=True),
        "unit_cost_source": _ex(str, allow_none=True),
        "estimated_replenishment_cost": _ex(float, allow_none=True),
        "required_volume_m3": _ex(float, allow_none=True),
        "urgent_low_stock_alert": _ex(bool),
        "status": _ex(str),
        "insufficient_data_reason": _ex(str, allow_none=True),
    },
}

CAP6_RISK_FACTORS_SCHEMAS: dict[str, dict[str, FieldSchemaSpec]] = {
    "overstock": {
        "policy_overstock_score": _ex(int, allow_none=True),
        "demand_overstock_score": _ex(int, allow_none=True),
        "target_policy_status": _ex(str),
    },
    "supplier_dependency": {
        "supplier_concentration_score": _ex(int, allow_none=True),
        "lead_time_variability_score": _ex(int, allow_none=True),
        "incoming_order_dependency_score": _ex(int, allow_none=True),
    },
    "warehouse_capacity": {
        "scope": _ex(str),
        "utilization_pct": _ex(float, allow_none=True),
        "warehouse_capacity_score": _ex(int, allow_none=True),
        "combined_overstock_capacity_pressure": _ex(bool),
    },
}

CAP7_CONSUMER_ITEM_SCHEMA: dict[str, FieldSchemaSpec] = {
    "product_id": _ex(str),
    "product_name": _so(str, allow_none=True),
    "category": _so(str),
    "on_hand_quantity": _ex(_NUMBER_TYPES),
    "occupied_volume_m3": _ex(float),
    "share_of_used_volume_pct": _ex(float),
}

CAP7_CATEGORY_ITEM_SCHEMA: dict[str, FieldSchemaSpec] = {
    "occupied_volume_m3": _ex(float),
    "share_of_used_volume_pct": _ex(float),
}

SUMMARY_RECORD_SCHEMAS: dict[str, dict[str, FieldSchemaSpec]] = {
    "inventory_risk_assessment": {
        "warehouse_id": _ex(str),
        "warehouse_name": _so(str, allow_none=True),
        "used_volume_m3": _ex(float, allow_none=True),
        "storage_capacity_m3": _ex(float, allow_none=True),
        "utilization_pct": _ex(float, allow_none=True),
        "warehouse_capacity_score": _ex(int, allow_none=True),
        "status": _ex(str),
        "scope": _ex(str),
    },
    "replenishment_requirement_analysis": {
        "warehouse_id": _ex(str),
        "warehouse_name": _so(str, allow_none=True),
        "items_requiring_replenishment": _ex(int),
        "total_recommended_units": _ex(int, allow_none=True),
        "total_estimated_cost": _ex(float, allow_none=True),
        "total_required_volume_m3": _ex(float, allow_none=True),
        "projected_available_capacity_m3": _ex(float, allow_none=True),
        "warehouse_projected_data_complete": _ex(bool),
        "capacity_feasible": _ex(bool, allow_none=True),
        "incomplete_quantity_items": _ex(int),
        "incomplete_cost_items": _ex(int),
        "incomplete_volume_items": _ex(int),
    },
}


# ---------------------------------------------------------------------------
# Primitive Type & Equality Helpers
# ---------------------------------------------------------------------------

def _matches_type(value: Any, spec: FieldSchemaSpec) -> bool:
    if value is None:
        return spec.allow_none
    # Strictly prevent bool from matching int/float
    if isinstance(value, bool):
        return bool in spec.expected_types
    non_bool_types = tuple(t for t in spec.expected_types if t is not bool)
    if not non_bool_types:
        return False
    if not isinstance(value, non_bool_types):
        return False
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return False
    if isinstance(value, list) and spec.item_type is not None:
        return all(
            isinstance(item, spec.item_type)
            and not (isinstance(item, bool) and spec.item_type is not bool)
            for item in value
        )
    return True


def _values_equal_exact(actual: Any, expected: Any) -> bool:
    if expected is None or actual is None:
        return actual is None and expected is None
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is bool and type(expected) is bool and actual is expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if isinstance(actual, float) and (math.isnan(actual) or math.isinf(actual)):
            return False
        if isinstance(expected, int) and isinstance(actual, int):
            return actual == expected
        return abs(float(actual) - float(expected)) <= FLOAT_TOLERANCE
    if isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            return False
        return all(_values_equal_exact(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(_values_equal_exact(actual[k], expected[k]) for k in expected)
    return type(actual) is type(expected) and actual == expected


def _record_key(capability: str, record: dict[str, Any], *, is_summary: bool = False) -> str:
    if is_summary or capability == "warehouse_capacity_analysis":
        return str(record.get("warehouse_id", "<missing_wh>"))
    return f"{record.get('product_id', '<missing_p>')}@{record.get('warehouse_id', '<missing_wh>')}"


def _contains_sensitive_text(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SENSITIVE_PATTERNS)


# ---------------------------------------------------------------------------
# Stage 1 (Schema) & Stage 2 (Exact-Value) Capability Payload Validators
# ---------------------------------------------------------------------------

def _validate_leaf(
    *,
    scenario_id: str,
    execution_id: str,
    rec_key: str,
    field_path: str,
    actual_present: bool,
    actual_val: Any,
    expected_val: Any,
    spec: FieldSchemaSpec,
    schema_violations: list[dict[str, Any]],
    value_mismatches: list[dict[str, Any]],
    counters: dict[str, int],
) -> None:
    if spec.classification not in (EXACT_VALUE_VALIDATED, SCHEMA_ONLY_VALIDATED):
        raise ValueError(
            f"Unclassified leaf path {field_path!r} ({spec.classification!r})"
        )

    is_exact = spec.classification == EXACT_VALUE_VALIDATED
    if is_exact:
        counters["exact_total"] += 1
    else:
        counters["schema_only_total"] += 1

    # Stage 1: Schema check
    schema_ok = True
    if not actual_present:
        schema_ok = False
        schema_violations.append({
            "scenario_id": scenario_id,
            "execution_id": execution_id,
            "record_key": rec_key,
            "field_path": field_path,
            "validation_mode": spec.classification,
            "expected_schema": spec.describe_schema(),
            "actual_value": "<MISSING_KEY>",
            "reason": "missing_required_key",
        })
    elif not _matches_type(actual_val, spec):
        schema_ok = False
        schema_violations.append({
            "scenario_id": scenario_id,
            "execution_id": execution_id,
            "record_key": rec_key,
            "field_path": field_path,
            "validation_mode": spec.classification,
            "expected_schema": spec.describe_schema(),
            "actual_value": actual_val,
            "reason": f"type_or_nullability_violation (got {type(actual_val).__name__})",
        })

    if not is_exact:
        if schema_ok:
            counters["schema_only_passed"] += 1
        return

    # Stage 2: Exact value check (EXACT_VALUE_VALIDATED only)
    if not actual_present:
        value_mismatches.append({
            "scenario_id": scenario_id,
            "execution_id": execution_id,
            "record_key": rec_key,
            "field_path": field_path,
            "validation_mode": EXACT_VALUE_VALIDATED,
            "expected_value": expected_val,
            "actual_value": "<MISSING_KEY>",
        })
    elif _values_equal_exact(actual_val, expected_val):
        counters["exact_matched"] += 1
    else:
        value_mismatches.append({
            "scenario_id": scenario_id,
            "execution_id": execution_id,
            "record_key": rec_key,
            "field_path": field_path,
            "validation_mode": EXACT_VALUE_VALIDATED,
            "expected_value": expected_val,
            "actual_value": actual_val,
        })


def validate_record_schema_and_values(
    *,
    scenario_id: str,
    execution_id: str,
    capability: str,
    actual_record: dict[str, Any],
    expected_record: dict[str, Any],
    is_summary: bool = False,
) -> dict[str, Any]:
    """
    Validate one capability ``data`` payload record in two independent stages:
    - Stage 1: Schema compliance (keys, types, nullability, container structure)
    - Stage 2: Exact-value comparison strictly on ``EXACT_VALUE_VALIDATED`` leaves.

    Zero double-counting: container objects are validated structurally without
    counting them as leaf instances alongside their child leaves.
    """
    schema_violations: list[dict[str, Any]] = []
    value_mismatches: list[dict[str, Any]] = []
    counters = {
        "exact_total": 0,
        "exact_matched": 0,
        "schema_only_total": 0,
        "schema_only_passed": 0,
    }
    rec_key = _record_key(capability, expected_record, is_summary=is_summary)

    if is_summary:
        schema = SUMMARY_RECORD_SCHEMAS[capability]
        expected_top_keys = set(schema.keys())
    else:
        schema = PRIMARY_RECORD_SCHEMAS[capability]
        expected_top_keys = set(schema.keys())
        if capability == "inventory_risk_assessment":
            expected_top_keys.add("risk_factors")
        elif capability == "warehouse_capacity_analysis":
            expected_top_keys.update(
                {"top_space_consumers", "category_volume_breakdown"}
            )

    # Guard against unclassified keys in expected ground truth
    unclassified_expected = set(expected_record.keys()) - expected_top_keys
    if unclassified_expected:
        raise ValueError(
            f"Unclassified expected field(s) in {execution_id} ({rec_key}): "
            f"{sorted(unclassified_expected)}"
        )

    # Check unexpected extra keys in actual record (Stage 1 schema violation)
    extra_actual = set(actual_record.keys()) - expected_top_keys
    for extra_key in sorted(extra_actual):
        schema_violations.append({
            "scenario_id": scenario_id,
            "execution_id": execution_id,
            "record_key": rec_key,
            "field_path": extra_key,
            "validation_mode": SCHEMA_ONLY_VALIDATED,
            "expected_schema": "<NOT_ALLOWED>",
            "actual_value": actual_record.get(extra_key),
            "reason": "unexpected_extra_key",
        })

    # Validate scalar/flat leaves
    for field_name, spec in schema.items():
        _validate_leaf(
            scenario_id=scenario_id,
            execution_id=execution_id,
            rec_key=rec_key,
            field_path=field_name,
            actual_present=(field_name in actual_record),
            actual_val=actual_record.get(field_name),
            expected_val=expected_record[field_name],
            spec=spec,
            schema_violations=schema_violations,
            value_mismatches=value_mismatches,
            counters=counters,
        )

    # Nested containers for Cap 6: risk_factors
    if not is_summary and capability == "inventory_risk_assessment":
        exp_rf = expected_record["risk_factors"]
        act_rf = actual_record.get("risk_factors")
        if not isinstance(act_rf, dict):
            schema_violations.append({
                "scenario_id": scenario_id,
                "execution_id": execution_id,
                "record_key": rec_key,
                "field_path": "risk_factors",
                "validation_mode": SCHEMA_ONLY_VALIDATED,
                "expected_schema": "dict",
                "actual_value": act_rf,
                "reason": "invalid_container_type",
            })
            act_rf = {}
        else:
            extra_rf = set(act_rf.keys()) - set(CAP6_RISK_FACTORS_SCHEMAS.keys())
            for ek in sorted(extra_rf):
                schema_violations.append({
                    "scenario_id": scenario_id,
                    "execution_id": execution_id,
                    "record_key": rec_key,
                    "field_path": f"risk_factors.{ek}",
                    "validation_mode": SCHEMA_ONLY_VALIDATED,
                    "expected_schema": "<NOT_ALLOWED>",
                    "actual_value": act_rf.get(ek),
                    "reason": "unexpected_extra_key",
                })

        for group_name, group_schema in CAP6_RISK_FACTORS_SCHEMAS.items():
            exp_group = exp_rf[group_name]
            act_group = act_rf.get(group_name)
            unclassified_g = set(exp_group.keys()) - set(group_schema.keys())
            if unclassified_g:
                raise ValueError(
                    f"Unclassified nested expected keys in risk_factors.{group_name}: "
                    f"{sorted(unclassified_g)}"
                )
            if not isinstance(act_group, dict):
                schema_violations.append({
                    "scenario_id": scenario_id,
                    "execution_id": execution_id,
                    "record_key": rec_key,
                    "field_path": f"risk_factors.{group_name}",
                    "validation_mode": SCHEMA_ONLY_VALIDATED,
                    "expected_schema": "dict",
                    "actual_value": act_group,
                    "reason": "invalid_container_type",
                })
                act_group = {}
            else:
                extra_g = set(act_group.keys()) - set(group_schema.keys())
                for ek in sorted(extra_g):
                    schema_violations.append({
                        "scenario_id": scenario_id,
                        "execution_id": execution_id,
                        "record_key": rec_key,
                        "field_path": f"risk_factors.{group_name}.{ek}",
                        "validation_mode": SCHEMA_ONLY_VALIDATED,
                        "expected_schema": "<NOT_ALLOWED>",
                        "actual_value": act_group.get(ek),
                        "reason": "unexpected_extra_key",
                    })
            for leaf_name, leaf_spec in group_schema.items():
                _validate_leaf(
                    scenario_id=scenario_id,
                    execution_id=execution_id,
                    rec_key=rec_key,
                    field_path=f"risk_factors.{group_name}.{leaf_name}",
                    actual_present=(leaf_name in act_group),
                    actual_val=act_group.get(leaf_name),
                    expected_val=exp_group[leaf_name],
                    spec=leaf_spec,
                    schema_violations=schema_violations,
                    value_mismatches=value_mismatches,
                    counters=counters,
                )

    # Nested collections for Cap 7: top_space_consumers & category_volume_breakdown
    if not is_summary and capability == "warehouse_capacity_analysis":
        exp_consumers = expected_record["top_space_consumers"]
        act_consumers = actual_record.get("top_space_consumers")
        if len(exp_consumers) == 0:
            _validate_leaf(
                scenario_id=scenario_id,
                execution_id=execution_id,
                rec_key=rec_key,
                field_path="top_space_consumers",
                actual_present=("top_space_consumers" in actual_record),
                actual_val=act_consumers,
                expected_val=[],
                spec=_ex(list),
                schema_violations=schema_violations,
                value_mismatches=value_mismatches,
                counters=counters,
            )
        else:
            if not isinstance(act_consumers, list):
                schema_violations.append({
                    "scenario_id": scenario_id,
                    "execution_id": execution_id,
                    "record_key": rec_key,
                    "field_path": "top_space_consumers",
                    "validation_mode": SCHEMA_ONLY_VALIDATED,
                    "expected_schema": "list[dict]",
                    "actual_value": act_consumers,
                    "reason": "invalid_container_type",
                })
                act_consumers = []
            elif len(act_consumers) != len(exp_consumers):
                value_mismatches.append({
                    "scenario_id": scenario_id,
                    "execution_id": execution_id,
                    "record_key": rec_key,
                    "field_path": "top_space_consumers.length",
                    "validation_mode": EXACT_VALUE_VALIDATED,
                    "expected_value": len(exp_consumers),
                    "actual_value": len(act_consumers),
                })

            for idx, exp_item in enumerate(exp_consumers):
                act_item = act_consumers[idx] if idx < len(act_consumers) else {}
                if not isinstance(act_item, dict):
                    schema_violations.append({
                        "scenario_id": scenario_id,
                        "execution_id": execution_id,
                        "record_key": rec_key,
                        "field_path": f"top_space_consumers[{idx}]",
                        "validation_mode": SCHEMA_ONLY_VALIDATED,
                        "expected_schema": "dict",
                        "actual_value": act_item,
                        "reason": "invalid_container_type",
                    })
                    act_item = {}
                else:
                    extra_c = set(act_item.keys()) - set(CAP7_CONSUMER_ITEM_SCHEMA.keys())
                    for ek in sorted(extra_c):
                        schema_violations.append({
                            "scenario_id": scenario_id,
                            "execution_id": execution_id,
                            "record_key": rec_key,
                            "field_path": f"top_space_consumers[{idx}].{ek}",
                            "validation_mode": SCHEMA_ONLY_VALIDATED,
                            "expected_schema": "<NOT_ALLOWED>",
                            "actual_value": act_item.get(ek),
                            "reason": "unexpected_extra_key",
                        })
                for c_key, c_spec in CAP7_CONSUMER_ITEM_SCHEMA.items():
                    _validate_leaf(
                        scenario_id=scenario_id,
                        execution_id=execution_id,
                        rec_key=rec_key,
                        field_path=f"top_space_consumers[{idx}].{c_key}",
                        actual_present=(c_key in act_item),
                        actual_val=act_item.get(c_key),
                        expected_val=exp_item[c_key],
                        spec=c_spec,
                        schema_violations=schema_violations,
                        value_mismatches=value_mismatches,
                        counters=counters,
                    )

        exp_cats = expected_record["category_volume_breakdown"]
        act_cats = actual_record.get("category_volume_breakdown")
        if len(exp_cats) == 0:
            _validate_leaf(
                scenario_id=scenario_id,
                execution_id=execution_id,
                rec_key=rec_key,
                field_path="category_volume_breakdown",
                actual_present=("category_volume_breakdown" in actual_record),
                actual_val=act_cats,
                expected_val={},
                spec=_ex(dict),
                schema_violations=schema_violations,
                value_mismatches=value_mismatches,
                counters=counters,
            )
        else:
            if not isinstance(act_cats, dict):
                schema_violations.append({
                    "scenario_id": scenario_id,
                    "execution_id": execution_id,
                    "record_key": rec_key,
                    "field_path": "category_volume_breakdown",
                    "validation_mode": SCHEMA_ONLY_VALIDATED,
                    "expected_schema": "dict[str, dict]",
                    "actual_value": act_cats,
                    "reason": "invalid_container_type",
                })
                act_cats = {}
            else:
                extra_cats = set(act_cats.keys()) - set(exp_cats.keys())
                for ek in sorted(extra_cats):
                    value_mismatches.append({
                        "scenario_id": scenario_id,
                        "execution_id": execution_id,
                        "record_key": rec_key,
                        "field_path": f"category_volume_breakdown.{ek}",
                        "validation_mode": EXACT_VALUE_VALIDATED,
                        "expected_value": "<NOT_PRESENT>",
                        "actual_value": act_cats.get(ek),
                    })

            for cat_name, exp_cat in exp_cats.items():
                act_cat = act_cats.get(cat_name)
                if not isinstance(act_cat, dict):
                    schema_violations.append({
                        "scenario_id": scenario_id,
                        "execution_id": execution_id,
                        "record_key": rec_key,
                        "field_path": f"category_volume_breakdown.{cat_name}",
                        "validation_mode": SCHEMA_ONLY_VALIDATED,
                        "expected_schema": "dict",
                        "actual_value": act_cat,
                        "reason": "missing_or_invalid_category_entry",
                    })
                    act_cat = {}
                for k_name, k_spec in CAP7_CATEGORY_ITEM_SCHEMA.items():
                    _validate_leaf(
                        scenario_id=scenario_id,
                        execution_id=execution_id,
                        rec_key=rec_key,
                        field_path=f"category_volume_breakdown.{cat_name}.{k_name}",
                        actual_present=(k_name in act_cat),
                        actual_val=act_cat.get(k_name),
                        expected_val=exp_cat[k_name],
                        spec=k_spec,
                        schema_violations=schema_violations,
                        value_mismatches=value_mismatches,
                        counters=counters,
                    )

    return {
        "record_key": rec_key,
        "schema_violations": schema_violations,
        "value_mismatches": value_mismatches,
        "counters": counters,
        "passed": (len(schema_violations) == 0 and len(value_mismatches) == 0),
    }


# ---------------------------------------------------------------------------
# Outer AgentOutput Contract Validity (Independent — Excluded from Leaf Counts)
# ---------------------------------------------------------------------------

def validate_outer_agent_output_contract(
    output: Any,
    *,
    expected_request_id: str,
    expected_task_id: str,
    expected_agent_name: str = "inventory_agent",
) -> tuple[bool, list[str]]:
    """
    Validate all 11 outer ``AgentOutput`` envelope fields independently:
    ``request_id``, ``task_id``, ``agent_name``, ``status``, ``summary``,
    ``metrics``, ``findings``, ``risks``, ``recommendations``, ``assumptions``,
    ``errors``.

    These outer envelope fields are strictly excluded from the 2,459 Option B
    and 369 Option A capability ``data`` payload leaf-field totals.
    """
    violations: list[str] = []

    if not isinstance(output, AgentOutput):
        return False, [
            f"Expected AgentOutput instance, got {type(output).__name__}."
        ]

    try:
        AgentOutput.model_validate(output.model_dump())
    except Exception as exc:
        violations.append(f"AgentOutput round-trip model_validate failed: {exc}")

    if output.request_id != expected_request_id:
        violations.append(
            f"request_id mismatch: expected {expected_request_id!r}, "
            f"got {output.request_id!r}."
        )
    if output.task_id != expected_task_id:
        violations.append(
            f"task_id mismatch: expected {expected_task_id!r}, "
            f"got {output.task_id!r}."
        )
    if output.agent_name != expected_agent_name:
        violations.append(
            f"agent_name mismatch: expected {expected_agent_name!r}, "
            f"got {output.agent_name!r}."
        )
    if output.status not in VALID_AGENT_STATUSES:
        violations.append(f"Invalid outer status: {output.status!r}.")
    if not isinstance(output.summary, str) or not output.summary.strip():
        violations.append("Outer summary must be a non-empty string.")
    if not isinstance(output.data, dict):
        violations.append("data must be a dict.")
    if not isinstance(output.metrics, dict):
        violations.append("Outer metrics must be a dict.")
    if not isinstance(output.findings, list) or not all(
        isinstance(f, Finding) for f in output.findings
    ):
        violations.append("Outer findings must be list[Finding].")
    if not isinstance(output.risks, list) or not all(
        isinstance(r, str) for r in output.risks
    ):
        violations.append("Outer risks must be list[str].")
    if not isinstance(output.recommendations, list) or not all(
        isinstance(rec, Recommendation) for rec in output.recommendations
    ):
        violations.append("Outer recommendations must be list[Recommendation].")
    if not isinstance(output.assumptions, list) or not all(
        isinstance(a, str) for a in output.assumptions
    ):
        violations.append("Outer assumptions must be list[str].")
    if not isinstance(output.errors, list) or not all(
        isinstance(e, AgentError) for e in output.errors
    ):
        violations.append("Outer errors must be list[AgentError].")

    # Check sensitive leakage in outer text fields
    for text_field in (
        output.summary,
        *[e.message for e in output.errors],
        *output.risks,
    ):
        if _contains_sensitive_text(str(text_field)):
            violations.append(
                "Sensitive credential, DSN, or raw SQL pattern detected in outer AgentOutput."
            )

    return len(violations) == 0, violations


# ---------------------------------------------------------------------------
# Dimension D: 8-Point Bidirectional Semantic Recommendation Validator
# ---------------------------------------------------------------------------

def _classify_recommendation(rec: Recommendation) -> Optional[str]:
    for canonical_id, spec in CANONICAL_RECOMMENDATIONS.items():
        if rec.action == spec["action"] and rec.reason == spec["reason"]:
            return canonical_id
    return None


def _check_recommendation_data_trigger(
    canonical_id: str,
    capability: str,
    actual_data: dict[str, Any],
) -> tuple[bool, str]:
    """Verify the business situation in actual_data supports the recommendation."""
    if capability == "inventory_risk_assessment":
        rows = actual_data.get("risk_results", [])
        if canonical_id == "CAP6_CRITICAL_STOCKOUT_REVIEW":
            ok = any(
                r.get("status") == "critical"
                and (r.get("stockout_risk_score") or 0) >= 85
                for r in rows
            )
            return ok, "requires critical product with stockout_risk_score >= 85"
        if canonical_id == "CAP6_CRITICAL_OVERSTOCK_REVIEW":
            ok = any(
                r.get("status") == "critical"
                and (r.get("overstock_risk_score") or 0) >= 85
                for r in rows
            )
            return ok, "requires critical product with overstock_risk_score >= 85"
        if canonical_id == "CAP6_COMBINED_OVERSTOCK_CAPACITY":
            ok = any(
                (r.get("risk_factors") or {})
                .get("warehouse_capacity", {})
                .get("combined_overstock_capacity_pressure")
                is True
                for r in rows
            )
            return ok, "requires combined_overstock_capacity_pressure == True"
        if canonical_id == "CAP6_INCOMPLETE_DATA_REVIEW":
            ok = any(r.get("status") == "insufficient_data" for r in rows)
            return ok, "requires at least one insufficient_data product"

    if capability == "warehouse_capacity_analysis":
        rows = actual_data.get("warehouse_results", [])
        if canonical_id == "CAP7_CONSTRAINED_WAREHOUSE_REBALANCE":
            ok = any(
                r.get("status") in ("high", "critical", "over_capacity")
                for r in rows
            )
            return ok, "requires warehouse in high/critical/over_capacity status"
        if canonical_id == "CAP7_INCOMING_BREACH_SCHEDULE_REVIEW":
            ok = any(r.get("incoming_breach_risk") is True for r in rows)
            return ok, "requires incoming_breach_risk == True"
        if canonical_id == "CAP7_POPULATE_VOLUME_CAPACITY":
            ok = any(
                r.get("current_data_complete") is False
                or r.get("incoming_volume_complete") is False
                for r in rows
            )
            return ok, "requires incomplete current or incoming volume data"

    if capability == "replenishment_requirement_analysis":
        rows = actual_data.get("replenishment_results", [])
        wh_rows = actual_data.get("warehouse_replenishment_summary", [])
        if canonical_id == "CAP8_MANUAL_URGENT_LOW_STOCK":
            ok = any(
                r.get("status") == "insufficient_data"
                and r.get("urgent_low_stock_alert") is True
                for r in rows
            )
            return ok, "requires insufficient_data with urgent_low_stock_alert == True"
        if canonical_id == "CAP8_FORWARD_URGENT_REPLENISHMENT":
            ok = any(r.get("status") == "urgent_replenishment" for r in rows)
            return ok, "requires urgent_replenishment record"
        if canonical_id == "CAP8_EXPEDITE_OPEN_PO":
            ok = any(r.get("status") == "expedite_incoming_order" for r in rows)
            return ok, "requires expedite_incoming_order record"
        if canonical_id == "CAP8_OPTIMIZE_CAPACITY_CONSTRAINED":
            ok = any(w.get("capacity_feasible") is False for w in wh_rows)
            return ok, "requires warehouse with capacity_feasible == False"

    return False, f"unsupported canonical class {canonical_id!r} for {capability!r}"


def validate_recommendations_dimension(
    execution: BusinessAccuracyExecution,
    output: AgentOutput,
) -> dict[str, Any]:
    """
    Validate Dimension D (recommendation_validity):
    - Caps 1-5: ``not_evaluated`` when ``recommendations == []``, ``failed`` if non-empty.
    - Caps 6-8: 8-point bidirectional semantic validation against the 11 canonical classes.
    """
    capability = execution.capability
    recs = output.recommendations

    if capability in (
        "stock_level_monitoring",
        "stockout_detection",
        "overstock_detection",
        "inventory_turnover_analysis",
        "reorder_point_monitoring",
    ):
        if not recs:
            return {
                "status": "not_evaluated",
                "reason": "capability_does_not_emit_recommendations",
                "violations": [],
            }
        return {
            "status": "failed",
            "reason": "unexpected_recommendations_for_cap1_to_5",
            "violations": [
                f"{capability} must not emit recommendations, got {len(recs)}."
            ],
        }

    violations: list[str] = []
    expected_classes = list(execution.expected_recommendation_classes)
    finding_by_title = {f.title: f for f in output.findings}
    emitted_classes: list[str] = []

    # Check every emitted recommendation (points 1-8)
    for idx, rec in enumerate(recs):
        # 1. Canonical class & capability match
        cid = _classify_recommendation(rec)
        if cid is None:
            violations.append(
                f"Emitted recommendation[{idx}] does not match any canonical "
                f"action/reason pair: action={rec.action!r}."
            )
            continue
        spec = CANONICAL_RECOMMENDATIONS[cid]
        if spec["capability"] != capability:
            violations.append(
                f"Recommendation {cid} belongs to {spec['capability']!r}, "
                f"not {capability!r}."
            )
        # 2. Verbatim priority
        if rec.priority != spec["priority"]:
            violations.append(
                f"Recommendation {cid} priority mismatch: expected "
                f"{spec['priority']!r}, got {rec.priority!r}."
            )
        # 3 & 6 & 7. Data trigger, data consistency, and necessity
        triggered, trigger_desc = _check_recommendation_data_trigger(
            cid, capability, output.data
        )
        if not triggered:
            violations.append(
                f"Recommendation {cid} not supported/necessary by actual data "
                f"({trigger_desc})."
            )
        # 4. Supporting Finding & non-empty evidence
        for req_title in spec["required_finding_titles"]:
            f_obj = finding_by_title.get(req_title)
            if f_obj is None:
                violations.append(
                    f"Recommendation {cid} missing supporting Finding {req_title!r}."
                )
            elif not f_obj.evidence:
                violations.append(
                    f"Supporting Finding {req_title!r} for {cid} has empty evidence."
                )
        # 8. Duplicate / contradiction check
        if cid in emitted_classes:
            violations.append(f"Duplicate canonical recommendation emitted: {cid}.")
        emitted_classes.append(cid)

    # Bidirectional completeness check: expected == emitted
    missing_expected = [c for c in expected_classes if c not in emitted_classes]
    unexpected_emitted = [c for c in emitted_classes if c not in expected_classes]
    for cid in missing_expected:
        violations.append(f"Missing expected recommendation class: {cid}.")
    for cid in unexpected_emitted:
        violations.append(f"Unexpected emitted recommendation class: {cid}.")

    return {
        "status": "passed" if not violations else "failed",
        "reason": None if not violations else "recommendation_validation_failed",
        "expected_classes": expected_classes,
        "emitted_classes": emitted_classes,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Dimension C: Risk Assessment Accuracy (Cap 6 Only)
# ---------------------------------------------------------------------------

def validate_risk_assessment_dimension(
    execution: BusinessAccuracyExecution,
    output: AgentOutput,
) -> dict[str, Any]:
    if execution.capability != "inventory_risk_assessment":
        return {
            "status": "not_evaluated",
            "reason": "non_risk_capability",
            "violations": [],
        }

    violations: list[str] = []
    weights = {
        "stockout_risk": 0.35,
        "overstock_risk": 0.25,
        "demand_uncertainty": 0.15,
        "supplier_dependency": 0.15,
    }
    max_w = 0.90
    min_conf = float(execution.tool_args.get("minimum_confidence", 0.5))
    wh_summary_by_id = {
        w["warehouse_id"]: w
        for w in output.data.get("warehouse_capacity_summary", [])
    }

    for row in output.data.get("risk_results", []):
        key = f"{row.get('product_id')}@{row.get('warehouse_id')}"
        scores = {
            "stockout_risk": row.get("stockout_risk_score"),
            "overstock_risk": row.get("overstock_risk_score"),
            "demand_uncertainty": row.get("demand_uncertainty_score"),
            "supplier_dependency": row.get("supplier_dependency_score"),
        }
        avail = {k: v for k, v in scores.items() if v is not None}
        avail_w = sum(weights[k] for k in avail)
        exp_conf = round(avail_w / max_w, 2)
        if not _values_equal_exact(row.get("data_confidence"), exp_conf):
            violations.append(
                f"{key}: data_confidence {row.get('data_confidence')} != {exp_conf}"
            )
        # Coupling law: demand_uncertainty present => stockout & overstock present
        if scores["demand_uncertainty"] is not None and (
            scores["stockout_risk"] is None or scores["overstock_risk"] is None
        ):
            violations.append(
                f"{key}: violates demand_uncertainty ==> (stockout AND overstock)"
            )

        # Warehouse-level isolation
        rf_wh = (row.get("risk_factors") or {}).get("warehouse_capacity") or {}
        if rf_wh.get("scope") != "warehouse_level":
            violations.append(
                f"{key}: warehouse_capacity scope must be 'warehouse_level'."
            )
        wh_rec = wh_summary_by_id.get(row.get("warehouse_id"))
        if wh_rec is not None:
            if wh_rec.get("scope") != "warehouse_level":
                violations.append(
                    f"{row.get('warehouse_id')}: summary scope != 'warehouse_level'."
                )
            if row.get("warehouse_capacity_score") != wh_rec.get("warehouse_capacity_score"):
                violations.append(
                    f"{key}: contextual warehouse_capacity_score mismatches summary."
                )

        # 4-dimension normalized weighted score & critical floor
        if not avail:
            if row.get("weighted_risk_score") is not None or row.get("overall_risk_score") is not None:
                violations.append(f"{key}: empty dims must yield None weighted/overall scores.")
            if row.get("status") != "insufficient_data":
                violations.append(f"{key}: empty dims must yield status='insufficient_data'.")
        else:
            raw_weighted = sum(avail[k] * weights[k] for k in avail) / avail_w
            exp_weighted = round(raw_weighted, 2)
            if not _values_equal_exact(row.get("weighted_risk_score"), exp_weighted):
                violations.append(
                    f"{key}: weighted_risk_score {row.get('weighted_risk_score')} != "
                    f"4-dim normalized {exp_weighted} (warehouse score must not leak)."
                )
            crit_det = any(v >= 85 for v in avail.values())
            if row.get("critical_dimension_detected") is not crit_det:
                violations.append(f"{key}: critical_dimension_detected mismatch.")
            if exp_conf < min_conf and not crit_det:
                if row.get("overall_risk_score") is not None or row.get("status") != "insufficient_data":
                    violations.append(
                        f"{key}: low confidence without critical dim must withhold overall_risk_score."
                    )
            elif crit_det:
                exp_floor = raw_weighted < 75.0
                exp_overall = round(max(raw_weighted, 75.0), 2)
                if row.get("critical_floor_applied") is not exp_floor:
                    violations.append(f"{key}: critical_floor_applied mismatch.")
                if not _values_equal_exact(row.get("overall_risk_score"), exp_overall):
                    violations.append(f"{key}: overall_risk_score mismatch after critical floor.")
                if row.get("status") != "critical":
                    violations.append(f"{key}: critical dim must classify status='critical'.")

        # Combined overstock + warehouse capacity pressure flag
        ov_score = scores["overstock_risk"]
        wh_score = row.get("warehouse_capacity_score")
        exp_combined = (
            ov_score is not None
            and ov_score >= 55
            and wh_score is not None
            and wh_score >= 75
        )
        if rf_wh.get("combined_overstock_capacity_pressure") is not exp_combined:
            violations.append(
                f"{key}: combined_overstock_capacity_pressure mismatch."
            )

    return {
        "status": "passed" if not violations else "failed",
        "reason": None if not violations else "risk_assessment_invariants_failed",
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Dimension E: Business Decision Consistency
# ---------------------------------------------------------------------------

def validate_consistency_dimension(
    execution: BusinessAccuracyExecution,
    output: AgentOutput,
) -> dict[str, Any]:
    violations: list[str] = []
    cap = execution.capability
    list_key = CAPABILITY_PRIMARY_LIST_KEY[cap]
    records = output.data.get(list_key, [])
    exp = execution.expected_agent_output

    if output.data.get("record_count") != len(records):
        violations.append(
            f"data.record_count ({output.data.get('record_count')}) != "
            f"len({list_key}) ({len(records)})."
        )
    if output.metrics.get("record_count") != len(records):
        violations.append(
            f"metrics.record_count ({output.metrics.get('record_count')}) != "
            f"len({list_key}) ({len(records)})."
        )

    # Check exact metrics, summary, findings, risks, assumptions, errors consistency
    if not _values_equal_exact(output.metrics, exp["metrics"]):
        violations.append(
            f"metrics mismatch: expected {exp['metrics']!r}, got {output.metrics!r}."
        )
    if output.summary != exp["summary"]:
        violations.append(
            f"summary mismatch: expected {exp['summary']!r}, got {output.summary!r}."
        )

    actual_findings = [f.model_dump() for f in output.findings]
    if not _values_equal_exact(actual_findings, exp["findings"]):
        violations.append("findings mismatch against expected literal findings.")
    if not _values_equal_exact(output.risks, exp["risks"]):
        violations.append("risks mismatch against expected literal risks.")
    if not _values_equal_exact(output.assumptions, exp["assumptions"]):
        violations.append("assumptions mismatch against expected literal assumptions.")
    actual_errors = [e.model_dump() for e in output.errors]
    if not _values_equal_exact(actual_errors, exp["errors"]):
        violations.append("errors mismatch against expected literal errors.")

    # Capability-specific top-level data envelope keys (non-record metadata)
    for meta_key in (
        "risk_assessment_period_days",
        "as_of_date",
        "analysis_period_days",
        "snapshot_dates_consistent",
    ):
        if meta_key in exp["data"]:
            if not _values_equal_exact(output.data.get(meta_key), exp["data"][meta_key]):
                violations.append(
                    f"data.{meta_key} mismatch: expected {exp['data'][meta_key]!r}, "
                    f"got {output.data.get(meta_key)!r}."
                )

    return {
        "status": "passed" if not violations else "failed",
        "reason": None if not violations else "business_consistency_failed",
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Full Execution Validation (All 5 Dimensions + Field Metrics + Subcases)
# ---------------------------------------------------------------------------

def validate_execution_result(
    execution: BusinessAccuracyExecution,
    output: Any,
    *,
    expected_request_id: str,
    expected_task_id: str,
) -> dict[str, Any]:
    """
    Validate a completed AgentOutput for one BusinessAccuracyExecution across:
    - Outer AgentOutput Contract Validity (independent dimension; 11 outer fields)
    - Dimension A (data_accuracy) + Stage 1/Stage 2 capability payload leaf metrics
    - Dimension B (business_rule_compliance)
    - Dimension C (risk_assessment_accuracy)
    - Dimension D (recommendation_validity)
    - Dimension E (business_decision_consistency)
    - All owned subcases
    """
    contract_ok, contract_violations = validate_outer_agent_output_contract(
        output,
        expected_request_id=expected_request_id,
        expected_task_id=expected_task_id,
        expected_agent_name="inventory_agent",
    )

    if not isinstance(output, AgentOutput) or output.status != execution.expected_agent_output["status"]:
        reason = "execution_failure"
        return _build_execution_failure_validation(
            execution,
            reason=reason,
            contract_ok=contract_ok,
            contract_violations=contract_violations,
            actual_status=getattr(output, "status", None),
            error_detail=(
                f"Expected status={execution.expected_agent_output['status']!r}, "
                f"got {getattr(output, 'status', None)!r}."
            ),
        )

    cap = execution.capability
    list_key = CAPABILITY_PRIMARY_LIST_KEY[cap]
    summary_key = CAPABILITY_SUMMARY_LIST_KEY[cap]

    exp_primary = execution.expected_agent_output["data"][list_key]
    act_primary = output.data.get(list_key)

    schema_violations: list[dict[str, Any]] = []
    value_mismatches: list[dict[str, Any]] = []
    primary_counters = {
        "exact_total": 0,
        "exact_matched": 0,
        "schema_only_total": 0,
        "schema_only_passed": 0,
    }
    summary_counters = {
        "exact_total": 0,
        "exact_matched": 0,
        "schema_only_total": 0,
        "schema_only_passed": 0,
    }
    primary_record_results: dict[str, dict[str, Any]] = {}
    summary_record_results: dict[str, dict[str, Any]] = {}

    if not isinstance(act_primary, list):
        schema_violations.append({
            "scenario_id": execution.parent_scenario_id,
            "execution_id": execution.execution_id,
            "record_key": "<ROOT>",
            "field_path": list_key,
            "validation_mode": SCHEMA_ONLY_VALIDATED,
            "expected_schema": "list[dict]",
            "actual_value": act_primary,
            "reason": "invalid_primary_list_type",
        })
        act_primary = []

    act_primary_by_key = {
        _record_key(cap, row, is_summary=False): row
        for row in act_primary
        if isinstance(row, dict)
    }
    exp_primary_keys = [
        _record_key(cap, row, is_summary=False) for row in exp_primary
    ]
    unexpected_primary = sorted(
        set(act_primary_by_key.keys()) - set(exp_primary_keys)
    )
    for extra_rk in unexpected_primary:
        value_mismatches.append({
            "scenario_id": execution.parent_scenario_id,
            "execution_id": execution.execution_id,
            "record_key": extra_rk,
            "field_path": list_key,
            "validation_mode": EXACT_VALUE_VALIDATED,
            "expected_value": "<NOT_PRESENT>",
            "actual_value": act_primary_by_key[extra_rk],
        })

    for exp_row in exp_primary:
        rk = _record_key(cap, exp_row, is_summary=False)
        act_row = act_primary_by_key.get(rk, {})
        rec_res = validate_record_schema_and_values(
            scenario_id=execution.parent_scenario_id,
            execution_id=execution.execution_id,
            capability=cap,
            actual_record=act_row,
            expected_record=exp_row,
            is_summary=False,
        )
        primary_record_results[rk] = rec_res
        schema_violations.extend(rec_res["schema_violations"])
        value_mismatches.extend(rec_res["value_mismatches"])
        for ck in primary_counters:
            primary_counters[ck] += rec_res["counters"][ck]

    # Summary records (Cap 6 warehouse_capacity_summary, Cap 8 warehouse_replenishment_summary)
    if summary_key is not None:
        exp_summary = execution.expected_agent_output["data"][summary_key]
        act_summary = output.data.get(summary_key)
        if not isinstance(act_summary, list):
            schema_violations.append({
                "scenario_id": execution.parent_scenario_id,
                "execution_id": execution.execution_id,
                "record_key": "<ROOT>",
                "field_path": summary_key,
                "validation_mode": SCHEMA_ONLY_VALIDATED,
                "expected_schema": "list[dict]",
                "actual_value": act_summary,
                "reason": "invalid_summary_list_type",
            })
            act_summary = []
        act_summary_by_key = {
            _record_key(cap, row, is_summary=True): row
            for row in act_summary
            if isinstance(row, dict)
        }
        exp_summary_keys = [
            _record_key(cap, row, is_summary=True) for row in exp_summary
        ]
        for extra_sk in sorted(set(act_summary_by_key.keys()) - set(exp_summary_keys)):
            value_mismatches.append({
                "scenario_id": execution.parent_scenario_id,
                "execution_id": execution.execution_id,
                "record_key": extra_sk,
                "field_path": summary_key,
                "validation_mode": EXACT_VALUE_VALIDATED,
                "expected_value": "<NOT_PRESENT>",
                "actual_value": act_summary_by_key[extra_sk],
            })
        for exp_srow in exp_summary:
            sk = _record_key(cap, exp_srow, is_summary=True)
            act_srow = act_summary_by_key.get(sk, {})
            sres = validate_record_schema_and_values(
                scenario_id=execution.parent_scenario_id,
                execution_id=execution.execution_id,
                capability=cap,
                actual_record=act_srow,
                expected_record=exp_srow,
                is_summary=True,
            )
            summary_record_results[sk] = sres
            schema_violations.extend(sres["schema_violations"])
            value_mismatches.extend(sres["value_mismatches"])
            for ck in summary_counters:
                summary_counters[ck] += sres["counters"][ck]

    # Dimension A: data_accuracy (exact values + schema-only compliance on capability data payload)
    dim_a_ok = len(schema_violations) == 0 and len(value_mismatches) == 0
    dim_a = {
        "status": "passed" if dim_a_ok else "failed",
        "reason": None if dim_a_ok else "capability_data_payload_mismatch",
        "schema_violation_count": len(schema_violations),
        "value_mismatch_count": len(value_mismatches),
    }

    # Dimension C: risk_assessment_accuracy
    dim_c = validate_risk_assessment_dimension(execution, output)

    # Dimension D: recommendation_validity
    dim_d = validate_recommendations_dimension(execution, output)

    # Dimension E: business_decision_consistency
    dim_e = validate_consistency_dimension(execution, output)

    # Dimension B: business_rule_compliance (all record business rules + status/reason accuracy + outer contract)
    dim_b_violations: list[str] = []
    if not contract_ok:
        dim_b_violations.extend(contract_violations)
    for vm in value_mismatches:
        dim_b_violations.append(
            f"{vm['record_key']}.{vm['field_path']}: expected {vm['expected_value']!r}, "
            f"got {vm['actual_value']!r}"
        )
    for sv in schema_violations:
        dim_b_violations.append(
            f"{sv['record_key']}.{sv['field_path']}: {sv['reason']}"
        )
    dim_b = {
        "status": "passed" if not dim_b_violations else "failed",
        "reason": None if not dim_b_violations else "business_rule_violation",
        "violations": dim_b_violations,
    }

    # Validate each owned subcase independently
    subcase_results: list[dict[str, Any]] = []
    for sc in execution.subcases:
        sc_failures: list[str] = []
        if sc.check_empty_list and len(act_primary) != 0:
            sc_failures.append(
                f"Expected empty {list_key}, got {len(act_primary)} records."
            )
        for rk in sc.record_keys:
            rres = primary_record_results.get(rk)
            if rres is None:
                sc_failures.append(f"Expected primary record {rk!r} not found.")
            elif not rres["passed"]:
                for vm in rres["value_mismatches"]:
                    sc_failures.append(
                        f"{rk}.{vm['field_path']}: expected {vm['expected_value']!r}, "
                        f"got {vm['actual_value']!r}"
                    )
                for sv in rres["schema_violations"]:
                    sc_failures.append(f"{rk}.{sv['field_path']}: {sv['reason']}")
        for sk in sc.summary_record_keys:
            sres = summary_record_results.get(sk)
            if sres is None:
                sc_failures.append(f"Expected summary record {sk!r} not found.")
            elif not sres["passed"]:
                for vm in sres["value_mismatches"]:
                    sc_failures.append(
                        f"summary.{sk}.{vm['field_path']}: expected {vm['expected_value']!r}, "
                        f"got {vm['actual_value']!r}"
                    )
                for sv in sres["schema_violations"]:
                    sc_failures.append(f"summary.{sk}.{sv['field_path']}: {sv['reason']}")
        if sc.check_metrics and not _values_equal_exact(
            output.metrics, execution.expected_agent_output["metrics"]
        ):
            sc_failures.append("metrics mismatch against expected literal metrics.")
        if sc.check_recommendations and dim_d["status"] == "failed":
            sc_failures.extend(dim_d["violations"])
        if sc.check_findings:
            actual_findings = [f.model_dump() for f in output.findings]
            if not _values_equal_exact(
                actual_findings, execution.expected_agent_output["findings"]
            ):
                sc_failures.append("findings mismatch against expected literal findings.")

        subcase_results.append({
            "subcase_id": sc.subcase_id,
            "parent_scenario_id": sc.parent_scenario_id,
            "execution_id": sc.execution_id,
            "capability": sc.capability,
            "contract_option": sc.contract_option,
            "business_rule": sc.business_rule,
            "outcome": "business_pass" if not sc_failures else "business_fail",
            "failure_reasons": sc_failures,
        })

    dimensions = {
        "data_accuracy": dim_a,
        "business_rule_compliance": dim_b,
        "risk_assessment_accuracy": dim_c,
        "recommendation_validity": dim_d,
        "business_decision_consistency": dim_e,
    }

    any_dim_failed = any(d["status"] == "failed" for d in dimensions.values())
    any_sc_failed = any(s["outcome"] == "business_fail" for s in subcase_results)
    outcome = (
        "business_pass"
        if (contract_ok and not any_dim_failed and not any_sc_failed)
        else "business_fail"
    )

    combined_counters = {
        ck: primary_counters[ck] + summary_counters[ck]
        for ck in primary_counters
    }

    return {
        "execution_id": execution.execution_id,
        "parent_scenario_id": execution.parent_scenario_id,
        "capability": cap,
        "contract_option": execution.contract_option,
        "outcome": outcome,
        "actual_status": output.status,
        "outer_contract_validity": {
            "status": "passed" if contract_ok else "failed",
            "envelope_fields_checked": list(OUTER_AGENT_OUTPUT_ENVELOPE_FIELDS),
            "excluded_from_payload_leaf_counts": True,
            "violations": contract_violations,
        },
        "dimensions": dimensions,
        "payload_field_counts": {
            "scope": "capability_data_payload_only",
            "primary_records_count": len(exp_primary),
            "summary_records_count": (
                len(execution.expected_agent_output["data"][summary_key])
                if summary_key is not None
                else 0
            ),
            "primary": primary_counters,
            "summary": summary_counters,
            "combined": combined_counters,
        },
        "value_mismatches": value_mismatches,
        "schema_violations": schema_violations,
        "subcases": subcase_results,
    }


def _build_execution_failure_validation(
    execution: BusinessAccuracyExecution,
    *,
    reason: str,
    contract_ok: bool,
    contract_violations: list[str],
    actual_status: Any,
    error_detail: str,
) -> dict[str, Any]:
    na_dim = {"status": "not_evaluated", "reason": reason}
    return {
        "execution_id": execution.execution_id,
        "parent_scenario_id": execution.parent_scenario_id,
        "capability": execution.capability,
        "contract_option": execution.contract_option,
        "outcome": "execution_failure",
        "actual_status": actual_status,
        "execution_error": error_detail,
        "outer_contract_validity": {
            "status": "passed" if contract_ok else "failed",
            "envelope_fields_checked": list(OUTER_AGENT_OUTPUT_ENVELOPE_FIELDS),
            "excluded_from_payload_leaf_counts": True,
            "violations": contract_violations,
        },
        "dimensions": {
            "data_accuracy": dict(na_dim),
            "business_rule_compliance": dict(na_dim),
            "risk_assessment_accuracy": dict(na_dim),
            "recommendation_validity": dict(na_dim),
            "business_decision_consistency": dict(na_dim),
        },
        "payload_field_counts": {
            "scope": "capability_data_payload_only",
            "primary_records_count": 0,
            "summary_records_count": 0,
            "primary": {
                "exact_total": 0,
                "exact_matched": 0,
                "schema_only_total": 0,
                "schema_only_passed": 0,
            },
            "summary": {
                "exact_total": 0,
                "exact_matched": 0,
                "schema_only_total": 0,
                "schema_only_passed": 0,
            },
            "combined": {
                "exact_total": 0,
                "exact_matched": 0,
                "schema_only_total": 0,
                "schema_only_passed": 0,
            },
        },
        "value_mismatches": [],
        "schema_violations": [],
        "subcases": [
            {
                "subcase_id": sc.subcase_id,
                "parent_scenario_id": sc.parent_scenario_id,
                "execution_id": sc.execution_id,
                "capability": sc.capability,
                "contract_option": sc.contract_option,
                "business_rule": sc.business_rule,
                "outcome": "not_evaluated",
                "reason": reason,
                "failure_reasons": [error_detail],
            }
            for sc in execution.subcases
        ],
    }
