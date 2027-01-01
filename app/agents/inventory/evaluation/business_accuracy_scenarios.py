"""
Phase 2 Business Accuracy Evaluation — Layer A: Static Ground Truth.

Contains:
- All 11 canonical recommendation action classes (Capabilities 6-8).
- All 24 parent evaluation scenarios, 27 controlled executions (EXEC_01 through
  EXEC_24 including A/B splits), and 113 unique subcases (34 Option A +
  79 Option B) with strict 1-to-1 execution ownership.
- All 115 complete literal expected primary record dictionaries (33 Option A +
  82 Option B) plus 12 Option B summary record dictionaries, embedded inside
  complete literal expected AgentOutput specifications (zero placeholders,
  zero aliases).
- Static controlled repository fixture data for each execution.

STRICT LAYER SEPARATION:
- This module MUST NEVER import or call production Services, Repositories,
  Tools, InventoryAgent, build_inventory_graph, or get_db_engine.
- This module MUST NEVER import ``unittest`` (doing so disables JSONL logging).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Canonical Recommendation Catalog (All 11 Classes — Capabilities 6-8)
# ---------------------------------------------------------------------------

CANONICAL_RECOMMENDATIONS: dict[str, dict[str, Any]] = {
    "CAP6_CRITICAL_STOCKOUT_REVIEW": {
        "capability": "inventory_risk_assessment",
        "action": (
            "Prioritize urgent replenishment review for critical "
            "stockout-risk SKUs."
        ),
        "reason": (
            "Critical stockout exposure risks immediate lost sales and "
            "fulfillment disruption."
        ),
        "priority": "high",
        "required_finding_titles": [
            "Critical Product Inventory Risk Detected"
        ],
    },
    "CAP6_CRITICAL_OVERSTOCK_REVIEW": {
        "capability": "inventory_risk_assessment",
        "action": (
            "Review critical overstock SKUs for markdowns, transfers, or "
            "replenishment holds."
        ),
        "reason": (
            "Excess inventory ties up working capital and increases "
            "holding costs."
        ),
        "priority": "high",
        "required_finding_titles": [
            "Critical Product Inventory Risk Detected"
        ],
    },
    "CAP6_COMBINED_OVERSTOCK_CAPACITY": {
        "capability": "inventory_risk_assessment",
        "action": (
            "De-prioritize incoming restocks and clear overstocked SKUs in "
            "capacity-constrained warehouses."
        ),
        "reason": (
            "Overstocked items are occupying scarce space in warehouses "
            "above 85% utilization."
        ),
        "priority": "high",
        "required_finding_titles": [
            "Combined Overstock and Warehouse Capacity Pressure"
        ],
    },
    "CAP6_INCOMPLETE_DATA_REVIEW": {
        "capability": "inventory_risk_assessment",
        "action": (
            "Verify missing sales history, policies, or PO records for "
            "products flagged with insufficient_data."
        ),
        "reason": (
            "Missing signals reduce assessment confidence and prevent full "
            "multi-dimensional risk scoring."
        ),
        "priority": "medium",
        "required_finding_titles": [
            "Incomplete Data for Subset of Products"
        ],
    },
    "CAP7_CONSTRAINED_WAREHOUSE_REBALANCE": {
        "capability": "warehouse_capacity_analysis",
        "action": (
            "Rebalance inventory or redirect incoming purchase orders away "
            "from constrained warehouses."
        ),
        "reason": (
            "High or over-capacity warehouses risk receiving delays and "
            "overflow storage costs."
        ),
        "priority": "high",
        "required_finding_titles": [
            "Constrained Warehouse Capacity Detected"
        ],
    },
    "CAP7_INCOMING_BREACH_SCHEDULE_REVIEW": {
        "capability": "warehouse_capacity_analysis",
        "action": (
            "Review expected arrival schedules and warehouse assignments for "
            "open purchase orders."
        ),
        "reason": (
            "Pending and in-transit deliveries will push warehouse "
            "utilization into a higher constraint tier."
        ),
        "priority": "high",
        "required_finding_titles": [
            "Incoming Shipments Projected to Breach Capacity Threshold"
        ],
    },
    "CAP7_POPULATE_VOLUME_CAPACITY": {
        "capability": "warehouse_capacity_analysis",
        "action": (
            "Populate missing warehouse storage capacities or product unit "
            "volumes."
        ),
        "reason": (
            "Incomplete volume or capacity metadata prevents complete "
            "warehouse and network utilization reporting."
        ),
        "priority": "medium",
        "required_finding_titles": [
            "Incomplete Capacity or Product Volume Data"
        ],
    },
    "CAP8_MANUAL_URGENT_LOW_STOCK": {
        "capability": "replenishment_requirement_analysis",
        "action": (
            "Immediately perform manual replenishment review for "
            "below-safety-stock items missing demand, lead-time, or "
            "target-stock data."
        ),
        "reason": (
            "Physical stock has breached safety stock even though automated "
            "quantity calculation was blocked."
        ),
        "priority": "high",
        "required_finding_titles": [
            "Urgent Low Stock With Incomplete Demand or Policy Data"
        ],
    },
    "CAP8_FORWARD_URGENT_REPLENISHMENT": {
        "capability": "replenishment_requirement_analysis",
        "action": (
            "Forward urgent replenishment requirements to purchasing "
            "optimization and approval workflow."
        ),
        "reason": (
            "Physical stock is at or below safety stock and open POs do not "
            "reach target stock."
        ),
        "priority": "high",
        "required_finding_titles": [
            "Urgent Replenishment Requirements Identified"
        ],
    },
    "CAP8_EXPEDITE_OPEN_PO": {
        "capability": "replenishment_requirement_analysis",
        "action": (
            "Expedite existing open purchase orders instead of creating "
            "duplicate replenishment orders."
        ),
        "reason": (
            "Inventory position already meets target stock once incoming "
            "shipments arrive."
        ),
        "priority": "high",
        "required_finding_titles": [
            "Incoming Purchase Orders Require Expediting"
        ],
    },
    "CAP8_OPTIMIZE_CAPACITY_CONSTRAINED": {
        "capability": "replenishment_requirement_analysis",
        "action": (
            "Route capacity-constrained replenishment requirements through "
            "the Optimization component for staggered delivery or warehouse "
            "reallocation."
        ),
        "reason": (
            "Executing full replenishment simultaneously would exceed "
            "physical warehouse storage capacity."
        ),
        "priority": "high",
        "required_finding_titles": [
            "Replenishment Exceeds Projected Warehouse Capacity"
        ],
    },
}

CAPABILITY_TO_TOOL_NAME: dict[str, str] = {
    "stock_level_monitoring": "stock_level_monitoring_tool",
    "stockout_detection": "stockout_detection_tool",
    "overstock_detection": "overstock_detection_tool",
    "inventory_turnover_analysis": "inventory_turnover_analysis_tool",
    "reorder_point_monitoring": "reorder_point_monitoring_tool",
    "inventory_risk_assessment": "inventory_risk_assessment_tool",
    "warehouse_capacity_analysis": "warehouse_capacity_analysis_tool",
    "replenishment_requirement_analysis": (
        "replenishment_requirement_analysis_tool"
    ),
}

CAPABILITY_PRIMARY_LIST_KEY: dict[str, str] = {
    "stock_level_monitoring": "stock_levels",
    "stockout_detection": "stockout_results",
    "overstock_detection": "overstock_results",
    "inventory_turnover_analysis": "turnover_results",
    "reorder_point_monitoring": "reorder_results",
    "inventory_risk_assessment": "risk_results",
    "warehouse_capacity_analysis": "warehouse_results",
    "replenishment_requirement_analysis": "replenishment_results",
}

CAPABILITY_SUMMARY_LIST_KEY: dict[str, Optional[str]] = {
    "stock_level_monitoring": None,
    "stockout_detection": None,
    "overstock_detection": None,
    "inventory_turnover_analysis": None,
    "reorder_point_monitoring": None,
    "inventory_risk_assessment": "warehouse_capacity_summary",
    "warehouse_capacity_analysis": None,
    "replenishment_requirement_analysis": "warehouse_replenishment_summary",
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SubcaseSpec:
    """Single independently validated business-rule subcase."""

    subcase_id: str
    parent_scenario_id: str
    execution_id: str
    capability: str
    contract_option: str  # "option_a" or "option_b"
    business_rule: str
    record_keys: tuple[str, ...] = ()
    summary_record_keys: tuple[str, ...] = ()
    check_metrics: bool = False
    check_recommendations: bool = False
    check_findings: bool = False
    check_empty_list: bool = False


@dataclass(frozen=True)
class BusinessAccuracyExecution:
    """One deterministic Agent execution belonging to a parent scenario."""

    execution_id: str
    parent_scenario_id: str
    capability: str
    expected_tool: str
    contract_option: str  # "option_a" or "option_b"
    task_description: str
    tool_args: dict[str, Any]
    repository_fixtures: dict[str, Any]
    expected_agent_output: dict[str, Any]
    expected_recommendation_classes: tuple[str, ...]
    subcases: tuple[SubcaseSpec, ...]


# ---------------------------------------------------------------------------
# Pure Date-Series Fixture Builders (Static Input Construction Only)
# ---------------------------------------------------------------------------

_D0 = date(2026, 3, 15)


def _daily_snapshots_series(
    product_id: str,
    warehouse_id: str,
    end_date: date,
    days: int,
    on_hand_quantity: int | float,
    reserved_quantity: int | float = 0,
    start_snapshot_id: int = 1,
    duplicate_last_day_older_on_hand: Optional[int | float] = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    snap_id = start_snapshot_id
    for offset in range(days - 1, -1, -1):
        snap_date = end_date - timedelta(days=offset)
        if offset == 0 and duplicate_last_day_older_on_hand is not None:
            rows.append({
                "snapshot_id": snap_id,
                "product_id": product_id,
                "warehouse_id": warehouse_id,
                "snapshot_date": snap_date,
                "on_hand_quantity": duplicate_last_day_older_on_hand,
                "reserved_quantity": reserved_quantity,
            })
            snap_id += 1
        rows.append({
            "snapshot_id": snap_id,
            "product_id": product_id,
            "warehouse_id": warehouse_id,
            "snapshot_date": snap_date,
            "on_hand_quantity": on_hand_quantity,
            "reserved_quantity": reserved_quantity,
        })
        snap_id += 1
    return rows


def _constant_daily_sales(
    product_id: str,
    warehouse_id: str,
    end_date: date,
    days: int,
    daily_qty: float,
) -> list[dict[str, Any]]:
    return [
        {
            "product_id": product_id,
            "warehouse_id": warehouse_id,
            "movement_day": end_date - timedelta(days=offset),
            "daily_sales_quantity": daily_qty,
        }
        for offset in range(days - 1, -1, -1)
    ]


def _single_day_sale(
    product_id: str,
    warehouse_id: str,
    movement_day: date,
    qty: float,
) -> dict[str, Any]:
    return {
        "product_id": product_id,
        "warehouse_id": warehouse_id,
        "movement_day": movement_day,
        "daily_sales_quantity": qty,
    }


def _sc(
    subcase_id: str,
    parent_scenario_id: str,
    execution_id: str,
    capability: str,
    contract_option: str,
    business_rule: str,
    record_keys: tuple[str, ...] = (),
    *,
    summary_record_keys: tuple[str, ...] = (),
    check_metrics: bool = False,
    check_recommendations: bool = False,
    check_findings: bool = False,
    check_empty_list: bool = False,
) -> SubcaseSpec:
    return SubcaseSpec(
        subcase_id=subcase_id,
        parent_scenario_id=parent_scenario_id,
        execution_id=execution_id,
        capability=capability,
        contract_option=contract_option,
        business_rule=business_rule,
        record_keys=record_keys,
        summary_record_keys=summary_record_keys,
        check_metrics=check_metrics,
        check_recommendations=check_recommendations,
        check_findings=check_findings,
        check_empty_list=check_empty_list,
    )


# ---------------------------------------------------------------------------
# All 27 Static Controlled Executions Across 24 Parent Scenarios
# ---------------------------------------------------------------------------

def _build_executions() -> tuple[BusinessAccuracyExecution, ...]:
    cap6_assumptions = [
        (
            "Product-level overall_risk_score uses 4 normalized product "
            "dimensions only (stockout=0.35, overstock=0.25, "
            "demand_uncertainty=0.15, supplier_dependency=0.15; "
            "max weight=0.90). Warehouse capacity is evaluated separately "
            "at warehouse scope using physical on_hand_quantity * volume_m3."
        ),
        (
            "Any product-level dimension score >= 85 triggers a critical "
            "floor of 75.0 while preserving weighted_risk_score for "
            "transparency."
        ),
        (
            "Demand uncertainty CV requires at least 80% daily snapshot "
            "coverage over the 30-day window; supplier concentration and "
            "lead-time variability require at least 2 historical POs."
        ),
        (
            "Missing dimensions are excluded from weight normalization "
            "rather than treated as zero."
        ),
    ]

    cap7_assumptions = [
        (
            "Physical warehouse occupancy is calculated from "
            "SUM(on_hand_quantity * product.volume_m3) because reserved "
            "stock still physically occupies warehouse space. "
            "reserved_volume_m3 is reported separately as informational."
        ),
        (
            "Projected occupancy includes only open pending and in_transit "
            "purchase orders with positive outstanding quantity and "
            "expected_arrival_date on or after the analysis as_of_date."
        ),
        (
            "Network utilization is volume-weighted "
            "(SUM(used_volume_m3) / SUM(storage_capacity_m3) * 100) and is "
            "withheld (None) whenever any warehouse has incomplete capacity "
            "or volume data."
        ),
    ]

    cap8_assumptions = [
        (
            "Replenishment quantities are calculated operational planning "
            "inputs using an order-up-to target_stock_level policy over "
            "inventory_position = available_quantity + incoming_quantity. "
            "InventoryAgent does not create purchase orders or approve "
            "purchasing decisions."
        ),
        (
            "Warehouse capacity feasibility reuses WarehouseCapacityService "
            "logic over current on-hand stock plus valid open POs."
        ),
        (
            "Warehouse and network totals for units, cost, and volume are "
            "withheld (None) whenever any required component is incomplete."
        ),
    ]

    # ---- EXEC_01 & EXEC_02: Capability 1 (stock_level_monitoring) ----
    exec_01 = BusinessAccuracyExecution(
        execution_id="EXEC_01",
        parent_scenario_id="BA_CAP01_NORMAL_AND_BOUNDARY",
        capability="stock_level_monitoring",
        expected_tool="stock_level_monitoring_tool",
        contract_option="option_a",
        task_description="Retrieve current stock levels for all warehouses.",
        tool_args={},
        repository_fixtures={
            "latest_snapshots": [
                {
                    "snapshot_id": 1,
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 100,
                    "reserved_quantity": 30,
                },
                {
                    "snapshot_id": 2,
                    "product_id": "P2",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 40,
                    "reserved_quantity": 40,
                },
                {
                    "snapshot_id": 3,
                    "product_id": "P3",
                    "warehouse_id": "WH2",
                    "snapshot_date": None,
                    "on_hand_quantity": 10,
                    "reserved_quantity": 15,
                },
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": (
                "Stock level monitoring completed successfully. "
                "Retrieved 3 records."
            ),
            "data": {
                "record_count": 3,
                "stock_levels": [
                    {
                        "product_id": "P1",
                        "warehouse_id": "WH1",
                        "snapshot_date": "2026-03-15",
                        "on_hand_quantity": 100,
                        "reserved_quantity": 30,
                        "available_quantity": 70,
                    },
                    {
                        "product_id": "P2",
                        "warehouse_id": "WH1",
                        "snapshot_date": "2026-03-15",
                        "on_hand_quantity": 40,
                        "reserved_quantity": 40,
                        "available_quantity": 0,
                    },
                    {
                        "product_id": "P3",
                        "warehouse_id": "WH2",
                        "snapshot_date": None,
                        "on_hand_quantity": 10,
                        "reserved_quantity": 15,
                        "available_quantity": -5,
                    },
                ],
            },
            "metrics": {"record_count": 3},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc(
                "SC_CAP01_POSITIVE_AVAIL",
                "BA_CAP01_NORMAL_AND_BOUNDARY",
                "EXEC_01",
                "stock_level_monitoring",
                "option_a",
                "available_quantity = on_hand - reserved (> 0)",
                ("P1@WH1",),
            ),
            _sc(
                "SC_CAP01_ZERO_AVAIL",
                "BA_CAP01_NORMAL_AND_BOUNDARY",
                "EXEC_01",
                "stock_level_monitoring",
                "option_a",
                "available_quantity = 0 when on_hand == reserved",
                ("P2@WH1",),
            ),
            _sc(
                "SC_CAP01_NEGATIVE_AVAIL",
                "BA_CAP01_NORMAL_AND_BOUNDARY",
                "EXEC_01",
                "stock_level_monitoring",
                "option_a",
                "negative available_quantity preserved with None snapshot_date",
                ("P3@WH2",),
            ),
        ),
    )

    exec_02 = BusinessAccuracyExecution(
        execution_id="EXEC_02",
        parent_scenario_id="BA_CAP01_EMPTY_SNAPSHOTS",
        capability="stock_level_monitoring",
        expected_tool="stock_level_monitoring_tool",
        contract_option="option_a",
        task_description="Retrieve current stock levels when snapshots are empty.",
        tool_args={},
        repository_fixtures={"latest_snapshots": []},
        expected_agent_output={
            "status": "completed",
            "summary": (
                "Stock level monitoring completed successfully. "
                "Retrieved 0 records."
            ),
            "data": {"record_count": 0, "stock_levels": []},
            "metrics": {"record_count": 0},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc(
                "SC_CAP01_EMPTY_RESULT",
                "BA_CAP01_EMPTY_SNAPSHOTS",
                "EXEC_02",
                "stock_level_monitoring",
                "option_a",
                "empty snapshot set returns empty list with record_count=0",
                check_empty_list=True,
                check_metrics=True,
            ),
        ),
    )

    # ---- EXEC_03 .. EXEC_05: Capability 2 (stockout_detection) ----
    exec_03 = BusinessAccuracyExecution(
        execution_id="EXEC_03",
        parent_scenario_id="BA_CAP02_SIMULATION_AND_PO_TIMING",
        capability="stockout_detection",
        expected_tool="stockout_detection_tool",
        contract_option="option_a",
        task_description="Detect stockouts and simulate incoming PO arrivals.",
        tool_args={"analysis_period_days": 30},
        repository_fixtures={
            "latest_snapshots": [
                {
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 10,
                    "reserved_quantity": 10,
                },
                {
                    "product_id": "P2",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 25,
                    "reserved_quantity": 5,
                },
                {
                    "product_id": "P3",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 20,
                    "reserved_quantity": 0,
                },
                {
                    "product_id": "P4",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 10,
                    "reserved_quantity": 0,
                },
                {
                    "product_id": "P5",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 10,
                    "reserved_quantity": 0,
                },
            ],
            "sales_history": [
                _single_day_sale("P2", "WH1", _D0, 150.0),
                _single_day_sale("P3", "WH1", _D0, 150.0),
                _single_day_sale("P4", "WH1", _D0, 150.0),
                _single_day_sale("P5", "WH1", _D0, 150.0),
            ],
            "open_incoming_shipments": [
                # P2: PO arrives day 5 (2026-03-20), stocks out on day 4 (2026-03-19)
                {
                    "purchase_order_id": "PO-2",
                    "po_item_id": "POI-2",
                    "product_id": "P2",
                    "warehouse_id": "WH1",
                    "expected_arrival_date": date(2026, 3, 20),
                    "status": "in_transit",
                    "ordered_quantity": 100,
                    "received_quantity": 0,
                },
                # P3: PO arrives day 3 (2026-03-18) before stockout on day 4
                {
                    "purchase_order_id": "PO-3",
                    "po_item_id": "POI-3",
                    "product_id": "P3",
                    "warehouse_id": "WH1",
                    "expected_arrival_date": date(2026, 3, 18),
                    "status": "in_transit",
                    "ordered_quantity": 200,
                    "received_quantity": 0,
                },
                # P4: Same-day PO (2026-03-15) excluded by strict > as_of_date
                {
                    "purchase_order_id": "PO-4",
                    "po_item_id": "POI-4",
                    "product_id": "P4",
                    "warehouse_id": "WH1",
                    "expected_arrival_date": date(2026, 3, 15),
                    "status": "pending",
                    "ordered_quantity": 100,
                    "received_quantity": 0,
                },
                # P5: PO arrives day 2 (2026-03-17), but demand consumed before arrival
                {
                    "purchase_order_id": "PO-5",
                    "po_item_id": "POI-5",
                    "product_id": "P5",
                    "warehouse_id": "WH1",
                    "expected_arrival_date": date(2026, 3, 17),
                    "status": "in_transit",
                    "ordered_quantity": 100,
                    "received_quantity": 0,
                },
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": (
                "Stockout detection completed successfully. "
                "Retrieved 5 records."
            ),
            "data": {
                "record_count": 5,
                "stockout_results": [
                    {
                        "product_id": "P1",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 10,
                        "reserved_quantity": 10,
                        "available_quantity": 0,
                        "average_daily_demand": None,
                        "days_of_inventory_remaining": 0,
                        "projected_stockout_date": "2026-03-15",
                        "status": "out_of_stock",
                        "incoming_quantity": 0,
                    },
                    {
                        "product_id": "P2",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 25,
                        "reserved_quantity": 5,
                        "available_quantity": 20,
                        "average_daily_demand": 5.0,
                        "days_of_inventory_remaining": 4.0,
                        "projected_stockout_date": "2026-03-19",
                        "status": "at_risk",
                        "incoming_quantity": 100,
                    },
                    {
                        "product_id": "P3",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 20,
                        "reserved_quantity": 0,
                        "available_quantity": 20,
                        "average_daily_demand": 5.0,
                        "days_of_inventory_remaining": 4.0,
                        "projected_stockout_date": None,
                        "status": "healthy",
                        "incoming_quantity": 200,
                    },
                    {
                        "product_id": "P4",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 10,
                        "reserved_quantity": 0,
                        "available_quantity": 10,
                        "average_daily_demand": 5.0,
                        "days_of_inventory_remaining": 2.0,
                        "projected_stockout_date": "2026-03-17",
                        "status": "at_risk",
                        "incoming_quantity": 0,
                    },
                    {
                        "product_id": "P5",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 10,
                        "reserved_quantity": 0,
                        "available_quantity": 10,
                        "average_daily_demand": 5.0,
                        "days_of_inventory_remaining": 2.0,
                        "projected_stockout_date": "2026-03-17",
                        "status": "at_risk",
                        "incoming_quantity": 100,
                    },
                ],
            },
            "metrics": {"record_count": 5},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc(
                "SC_CAP02_OUT_OF_STOCK",
                "BA_CAP02_SIMULATION_AND_PO_TIMING",
                "EXEC_03",
                "stockout_detection",
                "option_a",
                "available <= 0 -> out_of_stock on as_of_date",
                ("P1@WH1",),
            ),
            _sc(
                "SC_CAP02_AT_RISK_PO_TOO_LATE",
                "BA_CAP02_SIMULATION_AND_PO_TIMING",
                "EXEC_03",
                "stockout_detection",
                "option_a",
                "PO arriving after stockout date does not prevent at_risk",
                ("P2@WH1",),
            ),
            _sc(
                "SC_CAP02_HEALTHY_PO_IN_TIME",
                "BA_CAP02_SIMULATION_AND_PO_TIMING",
                "EXEC_03",
                "stockout_detection",
                "option_a",
                "PO arriving before depletion prevents stockout -> healthy",
                ("P3@WH1",),
            ),
            _sc(
                "SC_CAP02_SAME_DAY_PO_EXCLUDED",
                "BA_CAP02_SIMULATION_AND_PO_TIMING",
                "EXEC_03",
                "stockout_detection",
                "option_a",
                "same-day PO excluded by strict arrival_date > as_of_date",
                ("P4@WH1",),
            ),
            _sc(
                "SC_CAP02_ARRIVAL_DAY_DEMAND_BEFORE_PO",
                "BA_CAP02_SIMULATION_AND_PO_TIMING",
                "EXEC_03",
                "stockout_detection",
                "option_a",
                "daily demand consumed before same-day PO arrival",
                ("P5@WH1",),
            ),
        ),
    )

    exec_04 = BusinessAccuracyExecution(
        execution_id="EXEC_04",
        parent_scenario_id="BA_CAP02_MISSING_VS_ZERO_SALES",
        capability="stockout_detection",
        expected_tool="stockout_detection_tool",
        contract_option="option_a",
        task_description="Detect stockouts distinguishing missing vs zero sales.",
        tool_args={"analysis_period_days": 30},
        repository_fixtures={
            "latest_snapshots": [
                {
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 50,
                    "reserved_quantity": 0,
                },
                {
                    "product_id": "P2",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 50,
                    "reserved_quantity": 0,
                },
            ],
            "sales_history": [
                _single_day_sale("P2", "WH1", _D0, 0.0),
            ],
            "open_incoming_shipments": [],
        },
        expected_agent_output={
            "status": "completed",
            "summary": (
                "Stockout detection completed successfully. "
                "Retrieved 2 records."
            ),
            "data": {
                "record_count": 2,
                "stockout_results": [
                    {
                        "product_id": "P1",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 50,
                        "reserved_quantity": 0,
                        "available_quantity": 50,
                        "average_daily_demand": None,
                        "days_of_inventory_remaining": None,
                        "projected_stockout_date": None,
                        "status": "insufficient_data",
                        "incoming_quantity": 0,
                    },
                    {
                        "product_id": "P2",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 50,
                        "reserved_quantity": 0,
                        "available_quantity": 50,
                        "average_daily_demand": 0,
                        "days_of_inventory_remaining": None,
                        "projected_stockout_date": None,
                        "status": "insufficient_data",
                        "incoming_quantity": 0,
                    },
                ],
            },
            "metrics": {"record_count": 2},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc(
                "SC_CAP02_MISSING_SALES_NONE",
                "BA_CAP02_MISSING_VS_ZERO_SALES",
                "EXEC_04",
                "stockout_detection",
                "option_a",
                "missing sales yields average_daily_demand=None (not 0)",
                ("P1@WH1",),
            ),
            _sc(
                "SC_CAP02_ZERO_SALES_ZERO",
                "BA_CAP02_MISSING_VS_ZERO_SALES",
                "EXEC_04",
                "stockout_detection",
                "option_a",
                "explicit zero sales yields average_daily_demand=0",
                ("P2@WH1",),
            ),
        ),
    )

    exec_05 = BusinessAccuracyExecution(
        execution_id="EXEC_05",
        parent_scenario_id="BA_CAP02_PER_PAIR_DATE_WINDOWS",
        capability="stockout_detection",
        expected_tool="stockout_detection_tool",
        contract_option="option_a",
        task_description="Detect stockouts using per-pair snapshot date windows.",
        tool_args={"analysis_period_days": 30},
        repository_fixtures={
            "latest_snapshots": [
                {
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "snapshot_date": date(2026, 3, 15),
                    "on_hand_quantity": 100,
                    "reserved_quantity": 0,
                },
                {
                    "product_id": "P2",
                    "warehouse_id": "WH2",
                    "snapshot_date": date(2026, 3, 20),
                    "on_hand_quantity": 50,
                    "reserved_quantity": 0,
                },
            ],
            "sales_history": [
                # Within P1's window [2026-02-14, 2026-03-15]
                _single_day_sale("P1", "WH1", date(2026, 2, 16), 30.0),
                # Outside P2's window [2026-02-19, 2026-03-20]
                _single_day_sale("P2", "WH2", date(2026, 2, 16), 60.0),
            ],
            "open_incoming_shipments": [],
        },
        expected_agent_output={
            "status": "completed",
            "summary": (
                "Stockout detection completed successfully. "
                "Retrieved 2 records."
            ),
            "data": {
                "record_count": 2,
                "stockout_results": [
                    {
                        "product_id": "P1",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 100,
                        "reserved_quantity": 0,
                        "available_quantity": 100,
                        "average_daily_demand": 1.0,
                        "days_of_inventory_remaining": 100.0,
                        "projected_stockout_date": None,
                        "status": "healthy",
                        "incoming_quantity": 0,
                    },
                    {
                        "product_id": "P2",
                        "warehouse_id": "WH2",
                        "as_of_date": "2026-03-20",
                        "on_hand_quantity": 50,
                        "reserved_quantity": 0,
                        "available_quantity": 50,
                        "average_daily_demand": None,
                        "days_of_inventory_remaining": None,
                        "projected_stockout_date": None,
                        "status": "insufficient_data",
                        "incoming_quantity": 0,
                    },
                ],
            },
            "metrics": {"record_count": 2},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc(
                "SC_CAP02_WINDOW_PAIR_A",
                "BA_CAP02_PER_PAIR_DATE_WINDOWS",
                "EXEC_05",
                "stockout_detection",
                "option_a",
                "pair A includes sales inside its own 30-day window",
                ("P1@WH1",),
            ),
            _sc(
                "SC_CAP02_WINDOW_PAIR_B_EXCLUDES_STALE_SALES",
                "BA_CAP02_PER_PAIR_DATE_WINDOWS",
                "EXEC_05",
                "stockout_detection",
                "option_a",
                "pair B excludes stale sales outside its own 30-day window",
                ("P2@WH2",),
            ),
        ),
    )

    # ---- EXEC_06 .. EXEC_08: Capability 3 (overstock_detection) ----
    exec_06 = BusinessAccuracyExecution(
        execution_id="EXEC_06",
        parent_scenario_id="BA_CAP03_OR_LOGIC_AND_BOUNDARIES",
        capability="overstock_detection",
        expected_tool="overstock_detection_tool",
        contract_option="option_a",
        task_description="Detect overstock using OR logic over target and DOS.",
        tool_args={"analysis_period_days": 30, "max_days_of_supply": 120},
        repository_fixtures={
            "latest_snapshots": [
                {
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 130,
                    "reserved_quantity": 10,
                },
                {
                    "product_id": "P2",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 250,
                    "reserved_quantity": 0,
                },
                {
                    "product_id": "P3",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 300,
                    "reserved_quantity": 0,
                },
                {
                    "product_id": "P4",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 240,
                    "reserved_quantity": 0,
                },
            ],
            "replenishment_policies": [
                {
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "target_stock_level": 100,
                },
                {
                    "product_id": "P2",
                    "warehouse_id": "WH1",
                    "target_stock_level": 300,
                },
                {
                    "product_id": "P3",
                    "warehouse_id": "WH1",
                    "target_stock_level": 200,
                },
                {
                    "product_id": "P4",
                    "warehouse_id": "WH1",
                    "target_stock_level": 240,
                },
            ],
            "sales_history": [
                _single_day_sale("P1", "WH1", _D0, 60.0),
                _single_day_sale("P2", "WH1", _D0, 60.0),
                _single_day_sale("P3", "WH1", _D0, 60.0),
                _single_day_sale("P4", "WH1", _D0, 60.0),
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": (
                "Overstock detection completed successfully. "
                "Retrieved 4 records."
            ),
            "data": {
                "record_count": 4,
                "overstock_results": [
                    {
                        "product_id": "P1",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 130,
                        "reserved_quantity": 10,
                        "available_quantity": 120,
                        "target_stock_level": 100,
                        "excess_over_target": 20,
                        "average_daily_demand": 2.0,
                        "days_of_supply": 60.0,
                        "status": "overstock",
                        "overstock_reason": "exceeds_target_stock",
                    },
                    {
                        "product_id": "P2",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 250,
                        "reserved_quantity": 0,
                        "available_quantity": 250,
                        "target_stock_level": 300,
                        "excess_over_target": 0,
                        "average_daily_demand": 2.0,
                        "days_of_supply": 125.0,
                        "status": "overstock",
                        "overstock_reason": "exceeds_days_of_supply",
                    },
                    {
                        "product_id": "P3",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 300,
                        "reserved_quantity": 0,
                        "available_quantity": 300,
                        "target_stock_level": 200,
                        "excess_over_target": 100,
                        "average_daily_demand": 2.0,
                        "days_of_supply": 150.0,
                        "status": "overstock",
                        "overstock_reason": "both",
                    },
                    {
                        "product_id": "P4",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 240,
                        "reserved_quantity": 0,
                        "available_quantity": 240,
                        "target_stock_level": 240,
                        "excess_over_target": 0,
                        "average_daily_demand": 2.0,
                        "days_of_supply": 120.0,
                        "status": "healthy",
                        "overstock_reason": None,
                    },
                ],
            },
            "metrics": {"record_count": 4},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc(
                "SC_CAP03_EXCEEDS_TARGET",
                "BA_CAP03_OR_LOGIC_AND_BOUNDARIES",
                "EXEC_06",
                "overstock_detection",
                "option_a",
                "available > target_stock_level only -> exceeds_target_stock",
                ("P1@WH1",),
            ),
            _sc(
                "SC_CAP03_EXCEEDS_DOS",
                "BA_CAP03_OR_LOGIC_AND_BOUNDARIES",
                "EXEC_06",
                "overstock_detection",
                "option_a",
                "days_of_supply > 120 only -> exceeds_days_of_supply",
                ("P2@WH1",),
            ),
            _sc(
                "SC_CAP03_BOTH",
                "BA_CAP03_OR_LOGIC_AND_BOUNDARIES",
                "EXEC_06",
                "overstock_detection",
                "option_a",
                "exceeds both target and DOS -> overstock_reason='both'",
                ("P3@WH1",),
            ),
            _sc(
                "SC_CAP03_EXACT_BOUNDARY_HEALTHY",
                "BA_CAP03_OR_LOGIC_AND_BOUNDARIES",
                "EXEC_06",
                "overstock_detection",
                "option_a",
                "available == target and DOS == 120 -> healthy, excess=0",
                ("P4@WH1",),
            ),
        ),
    )

    exec_07 = BusinessAccuracyExecution(
        execution_id="EXEC_07",
        parent_scenario_id="BA_CAP03_PARTIAL_SIGNALS_AND_ZERO_STOCK",
        capability="overstock_detection",
        expected_tool="overstock_detection_tool",
        contract_option="option_a",
        task_description="Detect overstock with partial signals and zero stock.",
        tool_args={"analysis_period_days": 30, "max_days_of_supply": 120},
        repository_fixtures={
            "latest_snapshots": [
                {
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 150,
                    "reserved_quantity": 0,
                },
                {
                    "product_id": "P2",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 100,
                    "reserved_quantity": 0,
                },
                {
                    "product_id": "P3",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 100,
                    "reserved_quantity": 0,
                },
                {
                    "product_id": "P4",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 10,
                    "reserved_quantity": 10,
                },
            ],
            "replenishment_policies": [
                {
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "target_stock_level": 100,
                },
            ],
            "sales_history": [
                _single_day_sale("P2", "WH1", _D0, 60.0),
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": (
                "Overstock detection completed successfully. "
                "Retrieved 4 records."
            ),
            "data": {
                "record_count": 4,
                "overstock_results": [
                    {
                        "product_id": "P1",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 150,
                        "reserved_quantity": 0,
                        "available_quantity": 150,
                        "target_stock_level": 100,
                        "excess_over_target": 50,
                        "average_daily_demand": None,
                        "days_of_supply": None,
                        "status": "overstock",
                        "overstock_reason": "exceeds_target_stock",
                    },
                    {
                        "product_id": "P2",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 100,
                        "reserved_quantity": 0,
                        "available_quantity": 100,
                        "target_stock_level": None,
                        "excess_over_target": None,
                        "average_daily_demand": 2.0,
                        "days_of_supply": 50.0,
                        "status": "healthy",
                        "overstock_reason": None,
                    },
                    {
                        "product_id": "P3",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 100,
                        "reserved_quantity": 0,
                        "available_quantity": 100,
                        "target_stock_level": None,
                        "excess_over_target": None,
                        "average_daily_demand": None,
                        "days_of_supply": None,
                        "status": "insufficient_data",
                        "overstock_reason": None,
                    },
                    {
                        "product_id": "P4",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 10,
                        "reserved_quantity": 10,
                        "available_quantity": 0,
                        "target_stock_level": None,
                        "excess_over_target": None,
                        "average_daily_demand": None,
                        "days_of_supply": None,
                        "status": "healthy",
                        "overstock_reason": None,
                    },
                ],
            },
            "metrics": {"record_count": 4},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc(
                "SC_CAP03_POLICY_ONLY_OVERSTOCK",
                "BA_CAP03_PARTIAL_SIGNALS_AND_ZERO_STOCK",
                "EXEC_07",
                "overstock_detection",
                "option_a",
                "policy only with missing sales still classifies overstock",
                ("P1@WH1",),
            ),
            _sc(
                "SC_CAP03_DEMAND_ONLY_HEALTHY",
                "BA_CAP03_PARTIAL_SIGNALS_AND_ZERO_STOCK",
                "EXEC_07",
                "overstock_detection",
                "option_a",
                "demand only without policy classifies healthy, excess=None",
                ("P2@WH1",),
            ),
            _sc(
                "SC_CAP03_BOTH_MISSING_INSUFFICIENT",
                "BA_CAP03_PARTIAL_SIGNALS_AND_ZERO_STOCK",
                "EXEC_07",
                "overstock_detection",
                "option_a",
                "both policy and demand missing -> insufficient_data",
                ("P3@WH1",),
            ),
            _sc(
                "SC_CAP03_ZERO_STOCK_HEALTHY",
                "BA_CAP03_PARTIAL_SIGNALS_AND_ZERO_STOCK",
                "EXEC_07",
                "overstock_detection",
                "option_a",
                "zero available stock -> healthy even without signals",
                ("P4@WH1",),
            ),
        ),
    )

    exec_08 = BusinessAccuracyExecution(
        execution_id="EXEC_08",
        parent_scenario_id="BA_CAP03_ZERO_SALES_NOT_OVERSTOCK",
        capability="overstock_detection",
        expected_tool="overstock_detection_tool",
        contract_option="option_a",
        task_description="Verify zero sales without policy yields insufficient_data.",
        tool_args={"analysis_period_days": 30, "max_days_of_supply": 120},
        repository_fixtures={
            "latest_snapshots": [
                {
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 80,
                    "reserved_quantity": 0,
                },
            ],
            "replenishment_policies": [],
            "sales_history": [
                _single_day_sale("P1", "WH1", _D0, 0.0),
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": (
                "Overstock detection completed successfully. "
                "Retrieved 1 records."
            ),
            "data": {
                "record_count": 1,
                "overstock_results": [
                    {
                        "product_id": "P1",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "on_hand_quantity": 80,
                        "reserved_quantity": 0,
                        "available_quantity": 80,
                        "target_stock_level": None,
                        "excess_over_target": None,
                        "average_daily_demand": 0,
                        "days_of_supply": None,
                        "status": "insufficient_data",
                        "overstock_reason": None,
                    },
                ],
            },
            "metrics": {"record_count": 1},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc(
                "SC_CAP03_ZERO_SALES_NO_POLICY_INSUFFICIENT",
                "BA_CAP03_ZERO_SALES_NOT_OVERSTOCK",
                "EXEC_08",
                "overstock_detection",
                "option_a",
                "zero sales with no policy -> insufficient_data (avg_demand=0)",
                ("P1@WH1",),
            ),
        ),
    )

    # ---- EXEC_09 .. EXEC_11: Capability 4 (inventory_turnover_analysis) ----
    exec_09_daily = []
    for idx, pid in enumerate(("P1", "P2", "P3", "P4", "P5", "P6"), start=1):
        exec_09_daily.extend(
            _daily_snapshots_series(
                pid, "WH1", _D0, 30, 7300, start_snapshot_id=idx * 100
            )
        )
    # P7: duplicate snapshot on final day (older snapshot_id has 99999, newer has 7300)
    exec_09_daily.extend(
        _daily_snapshots_series(
            "P7",
            "WH1",
            _D0,
            30,
            7300,
            start_snapshot_id=700,
            duplicate_last_day_older_on_hand=99999,
        )
    )

    exec_09 = BusinessAccuracyExecution(
        execution_id="EXEC_09",
        parent_scenario_id="BA_CAP04_CLASSIFICATION_BOUNDARIES_AND_DEDUP",
        capability="inventory_turnover_analysis",
        expected_tool="inventory_turnover_analysis_tool",
        contract_option="option_a",
        task_description="Analyze unit-based inventory turnover across thresholds.",
        tool_args={
            "analysis_period_days": 30,
            "low_turnover_threshold": 4.0,
            "high_turnover_threshold": 12.0,
            "minimum_snapshot_coverage": 0.8,
        },
        repository_fixtures={
            "latest_snapshots": [
                {
                    "snapshot_id": i * 100 + 50,
                    "product_id": f"P{i}",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 7300,
                    "reserved_quantity": 0,
                }
                for i in range(1, 8)
            ],
            "daily_snapshots": exec_09_daily,
            "sales_history": [
                _single_day_sale("P1", "WH1", _D0, 2394.0),
                _single_day_sale("P2", "WH1", _D0, 2400.0),
                _single_day_sale("P3", "WH1", _D0, 2406.0),
                _single_day_sale("P4", "WH1", _D0, 7194.0),
                _single_day_sale("P5", "WH1", _D0, 7200.0),
                _single_day_sale("P6", "WH1", _D0, 7206.0),
                _single_day_sale("P7", "WH1", _D0, 2400.0),
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": (
                "Inventory turnover analysis completed successfully. "
                "Retrieved 7 records."
            ),
            "data": {
                "record_count": 7,
                "turnover_results": [
                    {
                        "product_id": "P1",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "analysis_period_days": 30,
                        "snapshot_days_count": 30,
                        "average_inventory": 7300.0,
                        "units_sold": 2394,
                        "period_turnover_ratio": 0.33,
                        "annualized_turnover_ratio": 3.99,
                        "days_inventory_outstanding": 91.48,
                        "status": "slow_moving",
                        "insufficient_data_reason": None,
                    },
                    {
                        "product_id": "P2",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "analysis_period_days": 30,
                        "snapshot_days_count": 30,
                        "average_inventory": 7300.0,
                        "units_sold": 2400,
                        "period_turnover_ratio": 0.33,
                        "annualized_turnover_ratio": 4.0,
                        "days_inventory_outstanding": 91.25,
                        "status": "healthy",
                        "insufficient_data_reason": None,
                    },
                    {
                        "product_id": "P3",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "analysis_period_days": 30,
                        "snapshot_days_count": 30,
                        "average_inventory": 7300.0,
                        "units_sold": 2406,
                        "period_turnover_ratio": 0.33,
                        "annualized_turnover_ratio": 4.01,
                        "days_inventory_outstanding": 91.02,
                        "status": "healthy",
                        "insufficient_data_reason": None,
                    },
                    {
                        "product_id": "P4",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "analysis_period_days": 30,
                        "snapshot_days_count": 30,
                        "average_inventory": 7300.0,
                        "units_sold": 7194,
                        "period_turnover_ratio": 0.99,
                        "annualized_turnover_ratio": 11.99,
                        "days_inventory_outstanding": 30.44,
                        "status": "healthy",
                        "insufficient_data_reason": None,
                    },
                    {
                        "product_id": "P5",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "analysis_period_days": 30,
                        "snapshot_days_count": 30,
                        "average_inventory": 7300.0,
                        "units_sold": 7200,
                        "period_turnover_ratio": 0.99,
                        "annualized_turnover_ratio": 12.0,
                        "days_inventory_outstanding": 30.42,
                        "status": "fast_moving",
                        "insufficient_data_reason": None,
                    },
                    {
                        "product_id": "P6",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "analysis_period_days": 30,
                        "snapshot_days_count": 30,
                        "average_inventory": 7300.0,
                        "units_sold": 7206,
                        "period_turnover_ratio": 0.99,
                        "annualized_turnover_ratio": 12.01,
                        "days_inventory_outstanding": 30.39,
                        "status": "fast_moving",
                        "insufficient_data_reason": None,
                    },
                    {
                        "product_id": "P7",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "analysis_period_days": 30,
                        "snapshot_days_count": 30,
                        "average_inventory": 7300.0,
                        "units_sold": 2400,
                        "period_turnover_ratio": 0.33,
                        "annualized_turnover_ratio": 4.0,
                        "days_inventory_outstanding": 91.25,
                        "status": "healthy",
                        "insufficient_data_reason": None,
                    },
                ],
            },
            "metrics": {"record_count": 7},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc(
                "SC_CAP04_TURNOVER_3_99",
                "BA_CAP04_CLASSIFICATION_BOUNDARIES_AND_DEDUP",
                "EXEC_09",
                "inventory_turnover_analysis",
                "option_a",
                "annualized turnover 3.99 < 4.0 -> slow_moving",
                ("P1@WH1",),
            ),
            _sc(
                "SC_CAP04_TURNOVER_4_00",
                "BA_CAP04_CLASSIFICATION_BOUNDARIES_AND_DEDUP",
                "EXEC_09",
                "inventory_turnover_analysis",
                "option_a",
                "annualized turnover 4.00 == 4.0 -> healthy",
                ("P2@WH1",),
            ),
            _sc(
                "SC_CAP04_TURNOVER_4_01",
                "BA_CAP04_CLASSIFICATION_BOUNDARIES_AND_DEDUP",
                "EXEC_09",
                "inventory_turnover_analysis",
                "option_a",
                "annualized turnover 4.01 -> healthy",
                ("P3@WH1",),
            ),
            _sc(
                "SC_CAP04_TURNOVER_11_99",
                "BA_CAP04_CLASSIFICATION_BOUNDARIES_AND_DEDUP",
                "EXEC_09",
                "inventory_turnover_analysis",
                "option_a",
                "annualized turnover 11.99 < 12.0 -> healthy",
                ("P4@WH1",),
            ),
            _sc(
                "SC_CAP04_TURNOVER_12_00",
                "BA_CAP04_CLASSIFICATION_BOUNDARIES_AND_DEDUP",
                "EXEC_09",
                "inventory_turnover_analysis",
                "option_a",
                "annualized turnover 12.00 == 12.0 -> fast_moving",
                ("P5@WH1",),
            ),
            _sc(
                "SC_CAP04_TURNOVER_12_01",
                "BA_CAP04_CLASSIFICATION_BOUNDARIES_AND_DEDUP",
                "EXEC_09",
                "inventory_turnover_analysis",
                "option_a",
                "annualized turnover 12.01 -> fast_moving",
                ("P6@WH1",),
            ),
            _sc(
                "SC_CAP04_DUP_SNAPSHOT_DEDUP",
                "BA_CAP04_CLASSIFICATION_BOUNDARIES_AND_DEDUP",
                "EXEC_09",
                "inventory_turnover_analysis",
                "option_a",
                "same-day duplicate snapshots deduplicated by max snapshot_id",
                ("P7@WH1",),
            ),
        ),
    )

    exec_10 = BusinessAccuracyExecution(
        execution_id="EXEC_10",
        parent_scenario_id="BA_CAP04_COVERAGE_BOUNDARY_AND_ZERO_AVG",
        capability="inventory_turnover_analysis",
        expected_tool="inventory_turnover_analysis_tool",
        contract_option="option_a",
        task_description="Analyze turnover snapshot coverage boundary and zero avg inventory.",
        tool_args={
            "analysis_period_days": 30,
            "low_turnover_threshold": 4.0,
            "high_turnover_threshold": 12.0,
            "minimum_snapshot_coverage": 0.8,
        },
        repository_fixtures={
            "latest_snapshots": [
                {
                    "snapshot_id": 100,
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 7300,
                    "reserved_quantity": 0,
                },
                {
                    "snapshot_id": 200,
                    "product_id": "P2",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 7300,
                    "reserved_quantity": 0,
                },
                {
                    "snapshot_id": 300,
                    "product_id": "P3",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 0,
                    "reserved_quantity": 0,
                },
            ],
            "daily_snapshots": (
                _daily_snapshots_series("P1", "WH1", _D0, 24, 7300, start_snapshot_id=1)
                + _daily_snapshots_series("P2", "WH1", _D0, 23, 7300, start_snapshot_id=101)
                + _daily_snapshots_series("P3", "WH1", _D0, 30, 0, start_snapshot_id=201)
            ),
            "sales_history": [
                _single_day_sale("P1", "WH1", _D0, 2400.0),
                _single_day_sale("P2", "WH1", _D0, 2400.0),
                _single_day_sale("P3", "WH1", _D0, 100.0),
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": (
                "Inventory turnover analysis completed successfully. "
                "Retrieved 3 records."
            ),
            "data": {
                "record_count": 3,
                "turnover_results": [
                    {
                        "product_id": "P1",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "analysis_period_days": 30,
                        "snapshot_days_count": 24,
                        "average_inventory": 7300.0,
                        "units_sold": 2400,
                        "period_turnover_ratio": 0.33,
                        "annualized_turnover_ratio": 4.0,
                        "days_inventory_outstanding": 91.25,
                        "status": "healthy",
                        "insufficient_data_reason": None,
                    },
                    {
                        "product_id": "P2",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "analysis_period_days": 30,
                        "snapshot_days_count": 23,
                        "average_inventory": 7300.0,
                        "units_sold": 2400,
                        "period_turnover_ratio": None,
                        "annualized_turnover_ratio": None,
                        "days_inventory_outstanding": None,
                        "status": "insufficient_data",
                        "insufficient_data_reason": "insufficient_snapshot_coverage",
                    },
                    {
                        "product_id": "P3",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "analysis_period_days": 30,
                        "snapshot_days_count": 30,
                        "average_inventory": 0.0,
                        "units_sold": 100,
                        "period_turnover_ratio": None,
                        "annualized_turnover_ratio": None,
                        "days_inventory_outstanding": None,
                        "status": "insufficient_data",
                        "insufficient_data_reason": "zero_average_inventory",
                    },
                ],
            },
            "metrics": {"record_count": 3},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc(
                "SC_CAP04_COVERAGE_24_OF_30_PASS",
                "BA_CAP04_COVERAGE_BOUNDARY_AND_ZERO_AVG",
                "EXEC_10",
                "inventory_turnover_analysis",
                "option_a",
                "24/30 == 0.80 snapshot coverage passes",
                ("P1@WH1",),
            ),
            _sc(
                "SC_CAP04_COVERAGE_23_OF_30_FAIL",
                "BA_CAP04_COVERAGE_BOUNDARY_AND_ZERO_AVG",
                "EXEC_10",
                "inventory_turnover_analysis",
                "option_a",
                "23/30 < 0.80 snapshot coverage -> insufficient_snapshot_coverage",
                ("P2@WH1",),
            ),
            _sc(
                "SC_CAP04_ZERO_AVG_INVENTORY",
                "BA_CAP04_COVERAGE_BOUNDARY_AND_ZERO_AVG",
                "EXEC_10",
                "inventory_turnover_analysis",
                "option_a",
                "zero average inventory -> zero_average_inventory without div-by-zero",
                ("P3@WH1",),
            ),
        ),
    )

    exec_11 = BusinessAccuracyExecution(
        execution_id="EXEC_11",
        parent_scenario_id="BA_CAP04_MISSING_VS_ZERO_SALES",
        capability="inventory_turnover_analysis",
        expected_tool="inventory_turnover_analysis_tool",
        contract_option="option_a",
        task_description="Analyze turnover distinguishing missing vs zero sales.",
        tool_args={"analysis_period_days": 30},
        repository_fixtures={
            "latest_snapshots": [
                {
                    "snapshot_id": 100,
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 100,
                    "reserved_quantity": 0,
                },
                {
                    "snapshot_id": 200,
                    "product_id": "P2",
                    "warehouse_id": "WH1",
                    "snapshot_date": _D0,
                    "on_hand_quantity": 100,
                    "reserved_quantity": 0,
                },
            ],
            "daily_snapshots": (
                _daily_snapshots_series("P1", "WH1", _D0, 30, 100, start_snapshot_id=1)
                + _daily_snapshots_series("P2", "WH1", _D0, 30, 100, start_snapshot_id=101)
            ),
            "sales_history": [
                _single_day_sale("P2", "WH1", _D0, 0.0),
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": (
                "Inventory turnover analysis completed successfully. "
                "Retrieved 2 records."
            ),
            "data": {
                "record_count": 2,
                "turnover_results": [
                    {
                        "product_id": "P1",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "analysis_period_days": 30,
                        "snapshot_days_count": 30,
                        "average_inventory": 100.0,
                        "units_sold": None,
                        "period_turnover_ratio": None,
                        "annualized_turnover_ratio": None,
                        "days_inventory_outstanding": None,
                        "status": "insufficient_data",
                        "insufficient_data_reason": "missing_sales_data",
                    },
                    {
                        "product_id": "P2",
                        "warehouse_id": "WH1",
                        "as_of_date": "2026-03-15",
                        "analysis_period_days": 30,
                        "snapshot_days_count": 30,
                        "average_inventory": 100.0,
                        "units_sold": 0,
                        "period_turnover_ratio": None,
                        "annualized_turnover_ratio": None,
                        "days_inventory_outstanding": None,
                        "status": "insufficient_data",
                        "insufficient_data_reason": "no_sales",
                    },
                ],
            },
            "metrics": {"record_count": 2},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc(
                "SC_CAP04_MISSING_SALES_NONE",
                "BA_CAP04_MISSING_VS_ZERO_SALES",
                "EXEC_11",
                "inventory_turnover_analysis",
                "option_a",
                "missing sales records -> units_sold=None, missing_sales_data",
                ("P1@WH1",),
            ),
            _sc(
                "SC_CAP04_ZERO_SALES_NO_SALES",
                "BA_CAP04_MISSING_VS_ZERO_SALES",
                "EXEC_11",
                "inventory_turnover_analysis",
                "option_a",
                "explicit zero sales -> units_sold=0, no_sales",
                ("P2@WH1",),
            ),
        ),
    )

    # ---- EXEC_12 .. EXEC_14B: Capability 5 (reorder_point_monitoring) ----
    exec_12 = BusinessAccuracyExecution(
        execution_id="EXEC_12",
        parent_scenario_id="BA_CAP05_VELOCITY_AND_PREVENTIVE_BOUNDARIES",
        capability="reorder_point_monitoring",
        expected_tool="reorder_point_monitoring_tool",
        contract_option="option_b",
        task_description="Monitor reorder points across demand velocity boundaries.",
        tool_args={"analysis_period_days": 30},
        repository_fixtures={
            "latest_snapshots": [
                {"product_id": "P1", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 21, "reserved_quantity": 0},
                {"product_id": "P2", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 30, "reserved_quantity": 0},
                {"product_id": "P3", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 22, "reserved_quantity": 0},
                {"product_id": "P4", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 42, "reserved_quantity": 0},
                {"product_id": "P5", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P6", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 55, "reserved_quantity": 0},
            ],
            "replenishment_policies": [
                {"product_id": "P1", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 200},
                {"product_id": "P2", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 200},
                {"product_id": "P3", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 200},
                {"product_id": "P4", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 250},
                {"product_id": "P5", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 250},
                {"product_id": "P6", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 250},
            ],
            "sales_history": [
                _single_day_sale("P1", "WH1", _D0, 29.7),
                _single_day_sale("P2", "WH1", _D0, 30.0),
                _single_day_sale("P3", "WH1", _D0, 30.3),
                _single_day_sale("P4", "WH1", _D0, 74.7),
                _single_day_sale("P5", "WH1", _D0, 75.0),
                _single_day_sale("P6", "WH1", _D0, 75.3),
            ],
            "open_incoming_shipments": [],
            "historical_lead_times": [
                {"product_id": f"P{i}", "warehouse_id": "WH1", "avg_lead_time_days": 10.0, "po_count": 2}
                for i in range(1, 7)
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Reorder point monitoring completed successfully. Retrieved 6 records.",
            "data": {
                "record_count": 6,
                "reorder_results": [
                    {"product_id": "P1", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 21, "reserved_quantity": 0, "available_quantity": 21, "incoming_quantity": 0, "inventory_position": 21, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 200, "average_daily_demand": 0.99, "demand_classification": "slow_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 19.9, "preventive_reorder_threshold": None, "effective_reorder_point": 19.9, "status": "healthy", "insufficient_data_reason": None},
                    {"product_id": "P2", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 30, "reserved_quantity": 0, "available_quantity": 30, "incoming_quantity": 0, "inventory_position": 30, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 200, "average_daily_demand": 1.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 20.0, "preventive_reorder_threshold": None, "effective_reorder_point": 20.0, "status": "healthy", "insufficient_data_reason": None},
                    {"product_id": "P3", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 22, "reserved_quantity": 0, "available_quantity": 22, "incoming_quantity": 0, "inventory_position": 22, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 200, "average_daily_demand": 1.01, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 20.1, "preventive_reorder_threshold": None, "effective_reorder_point": 20.1, "status": "near_reorder", "insufficient_data_reason": None},
                    {"product_id": "P4", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 42, "reserved_quantity": 0, "available_quantity": 42, "incoming_quantity": 0, "inventory_position": 42, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 250, "average_daily_demand": 2.49, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 34.9, "preventive_reorder_threshold": None, "effective_reorder_point": 34.9, "status": "healthy", "insufficient_data_reason": None},
                    {"product_id": "P5", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 250, "average_daily_demand": 2.5, "demand_classification": "fast_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 35.0, "preventive_reorder_threshold": 50.0, "effective_reorder_point": 50.0, "status": "preventive_reorder", "insufficient_data_reason": None},
                    {"product_id": "P6", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 55, "reserved_quantity": 0, "available_quantity": 55, "incoming_quantity": 0, "inventory_position": 55, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 250, "average_daily_demand": 2.51, "demand_classification": "fast_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 35.1, "preventive_reorder_threshold": 50.0, "effective_reorder_point": 50.0, "status": "near_reorder", "insufficient_data_reason": None},
                ],
            },
            "metrics": {"record_count": 6},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc("SC_CAP05_VEL_BELOW_1_0", "BA_CAP05_VELOCITY_AND_PREVENTIVE_BOUNDARIES", "EXEC_12", "reorder_point_monitoring", "option_b", "0.99/day -> slow_moving, no preventive threshold", ("P1@WH1",)),
            _sc("SC_CAP05_VEL_EXACT_1_0", "BA_CAP05_VELOCITY_AND_PREVENTIVE_BOUNDARIES", "EXEC_12", "reorder_point_monitoring", "option_b", "1.00/day -> medium_moving", ("P2@WH1",)),
            _sc("SC_CAP05_VEL_ABOVE_1_0", "BA_CAP05_VELOCITY_AND_PREVENTIVE_BOUNDARIES", "EXEC_12", "reorder_point_monitoring", "option_b", "1.01/day -> medium_moving, near_reorder within 15% buffer", ("P3@WH1",)),
            _sc("SC_CAP05_VEL_BELOW_2_5", "BA_CAP05_VELOCITY_AND_PREVENTIVE_BOUNDARIES", "EXEC_12", "reorder_point_monitoring", "option_b", "2.49/day -> medium_moving, no preventive threshold", ("P4@WH1",)),
            _sc("SC_CAP05_VEL_EXACT_2_5", "BA_CAP05_VELOCITY_AND_PREVENTIVE_BOUNDARIES", "EXEC_12", "reorder_point_monitoring", "option_b", "2.50/day -> fast_moving, preventive_reorder at 20% remaining", ("P5@WH1",)),
            _sc("SC_CAP05_VEL_ABOVE_2_5", "BA_CAP05_VELOCITY_AND_PREVENTIVE_BOUNDARIES", "EXEC_12", "reorder_point_monitoring", "option_b", "2.51/day -> fast_moving, near_reorder above preventive threshold", ("P6@WH1",)),
        ),
    )

    exec_13 = BusinessAccuracyExecution(
        execution_id="EXEC_13",
        parent_scenario_id="BA_CAP05_STATUS_PRECEDENCE_AND_OPEN_PO",
        capability="reorder_point_monitoring",
        expected_tool="reorder_point_monitoring_tool",
        contract_option="option_b",
        task_description="Monitor reorder point status precedence and open POs.",
        tool_args={"analysis_period_days": 30},
        repository_fixtures={
            "latest_snapshots": [
                {"product_id": "P1", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 25, "reserved_quantity": 5},
                {"product_id": "P2", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 35, "reserved_quantity": 0},
                {"product_id": "P3", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 35, "reserved_quantity": 0},
                {"product_id": "P4", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 60, "reserved_quantity": 0},
                {"product_id": "P5", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 35, "reserved_quantity": 0},
            ],
            "replenishment_policies": [
                {"product_id": f"P{i}", "warehouse_id": "WH1", "safety_stock": 20, "reorder_level": 40, "target_stock_level": 200}
                for i in range(1, 6)
            ],
            "sales_history": [
                _single_day_sale(f"P{i}", "WH1", _D0, 60.0) for i in range(1, 6)
            ],
            "open_incoming_shipments": [
                {"product_id": "P1", "warehouse_id": "WH1", "expected_arrival_date": date(2026, 3, 20), "status": "in_transit", "ordered_quantity": 100, "received_quantity": 0},
                {"product_id": "P2", "warehouse_id": "WH1", "expected_arrival_date": date(2026, 3, 20), "status": "pending", "ordered_quantity": 5, "received_quantity": 0},
                {"product_id": "P3", "warehouse_id": "WH1", "expected_arrival_date": date(2026, 3, 20), "status": "in_transit", "ordered_quantity": 30, "received_quantity": 0},
                # P5: same-day PO included by >= as_of_date
                {"product_id": "P5", "warehouse_id": "WH1", "expected_arrival_date": date(2026, 3, 15), "status": "in_transit", "ordered_quantity": 50, "received_quantity": 0},
            ],
            "historical_lead_times": [
                {"product_id": f"P{i}", "warehouse_id": "WH1", "avg_lead_time_days": 10.0, "po_count": 2}
                for i in range(1, 6)
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Reorder point monitoring completed successfully. Retrieved 5 records.",
            "data": {
                "record_count": 5,
                "reorder_results": [
                    {"product_id": "P1", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 25, "reserved_quantity": 5, "available_quantity": 20, "incoming_quantity": 100, "inventory_position": 120, "safety_stock": 20, "configured_reorder_level": 40, "target_stock_level": 200, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 40.0, "preventive_reorder_threshold": None, "effective_reorder_point": 40.0, "status": "below_safety_stock", "insufficient_data_reason": None},
                    {"product_id": "P2", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 35, "reserved_quantity": 0, "available_quantity": 35, "incoming_quantity": 5, "inventory_position": 40, "safety_stock": 20, "configured_reorder_level": 40, "target_stock_level": 200, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 40.0, "preventive_reorder_threshold": None, "effective_reorder_point": 40.0, "status": "reorder_required", "insufficient_data_reason": None},
                    {"product_id": "P3", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 35, "reserved_quantity": 0, "available_quantity": 35, "incoming_quantity": 30, "inventory_position": 65, "safety_stock": 20, "configured_reorder_level": 40, "target_stock_level": 200, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 40.0, "preventive_reorder_threshold": None, "effective_reorder_point": 40.0, "status": "on_order_below_reorder", "insufficient_data_reason": None},
                    {"product_id": "P4", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 60, "reserved_quantity": 0, "available_quantity": 60, "incoming_quantity": 0, "inventory_position": 60, "safety_stock": 20, "configured_reorder_level": 40, "target_stock_level": 200, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 40.0, "preventive_reorder_threshold": None, "effective_reorder_point": 40.0, "status": "healthy", "insufficient_data_reason": None},
                    {"product_id": "P5", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 35, "reserved_quantity": 0, "available_quantity": 35, "incoming_quantity": 50, "inventory_position": 85, "safety_stock": 20, "configured_reorder_level": 40, "target_stock_level": 200, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 40.0, "preventive_reorder_threshold": None, "effective_reorder_point": 40.0, "status": "on_order_below_reorder", "insufficient_data_reason": None},
                ],
            },
            "metrics": {"record_count": 5},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc("SC_CAP05_BELOW_SAFETY_STOCK", "BA_CAP05_STATUS_PRECEDENCE_AND_OPEN_PO", "EXEC_13", "reorder_point_monitoring", "option_b", "available <= safety_stock takes precedence over incoming PO", ("P1@WH1",)),
            _sc("SC_CAP05_REORDER_REQUIRED", "BA_CAP05_STATUS_PRECEDENCE_AND_OPEN_PO", "EXEC_13", "reorder_point_monitoring", "option_b", "inventory_position <= calculated_rop -> reorder_required", ("P2@WH1",)),
            _sc("SC_CAP05_ON_ORDER_BELOW_REORDER", "BA_CAP05_STATUS_PRECEDENCE_AND_OPEN_PO", "EXEC_13", "reorder_point_monitoring", "option_b", "available <= ROP but inventory_position > ROP -> on_order_below_reorder", ("P3@WH1",)),
            _sc("SC_CAP05_HEALTHY", "BA_CAP05_STATUS_PRECEDENCE_AND_OPEN_PO", "EXEC_13", "reorder_point_monitoring", "option_b", "available and inventory_position above ROP+buffer -> healthy", ("P4@WH1",)),
            _sc("SC_CAP05_SAME_DAY_PO_INCLUDED", "BA_CAP05_STATUS_PRECEDENCE_AND_OPEN_PO", "EXEC_13", "reorder_point_monitoring", "option_b", "same-day PO included via expected_arrival_date >= as_of_date", ("P5@WH1",)),
        ),
    )

    exec_14a = BusinessAccuracyExecution(
        execution_id="EXEC_14A",
        parent_scenario_id="BA_CAP05_MISSING_DATA_AND_LEADTIME_FALLBACK",
        capability="reorder_point_monitoring",
        expected_tool="reorder_point_monitoring_tool",
        contract_option="option_b",
        task_description="Monitor reorder points with missing data and lead-time hierarchy.",
        tool_args={"analysis_period_days": 30, "default_lead_time_days": None},
        repository_fixtures={
            "latest_snapshots": [
                {"product_id": "P1", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P2", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P3", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P4", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P5", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P6", "warehouse_id": "WH2", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P8", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
            ],
            "replenishment_policies": [
                # P1 missing policy
                {"product_id": "P2", "warehouse_id": "WH1", "safety_stock": 0, "reorder_level": 0, "target_stock_level": 0},
                {"product_id": "P3", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 200},
                {"product_id": "P4", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 200},
                {"product_id": "P5", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 200},
                {"product_id": "P6", "warehouse_id": "WH2", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 200},
                {"product_id": "P8", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 200},
            ],
            "sales_history": [
                _single_day_sale("P1", "WH1", _D0, 60.0),
                _single_day_sale("P2", "WH1", _D0, 60.0),
                # P3 missing sales
                _single_day_sale("P4", "WH1", _D0, 0.0),
                _single_day_sale("P5", "WH1", _D0, 60.0),
                _single_day_sale("P6", "WH2", _D0, 60.0),
                _single_day_sale("P8", "WH1", _D0, 60.0),
            ],
            "open_incoming_shipments": [],
            "historical_lead_times": [
                {"product_id": "P1", "warehouse_id": "WH1", "avg_lead_time_days": 10.0, "po_count": 2},
                {"product_id": "P2", "warehouse_id": "WH1", "avg_lead_time_days": 10.0, "po_count": 2},
                {"product_id": "P3", "warehouse_id": "WH1", "avg_lead_time_days": 10.0, "po_count": 2},
                {"product_id": "P4", "warehouse_id": "WH1", "avg_lead_time_days": 10.0, "po_count": 2},
                # P5: pair precedence (6.0 at WH1 over 14.0 at WH2)
                {"product_id": "P5", "warehouse_id": "WH1", "avg_lead_time_days": 6.0, "po_count": 2},
                {"product_id": "P5", "warehouse_id": "WH2", "avg_lead_time_days": 14.0, "po_count": 4},
                # P6: weighted product fallback for WH2: (6*1 + 10*3) / 4 = 9.0
                {"product_id": "P6", "warehouse_id": "WH1", "avg_lead_time_days": 6.0, "po_count": 1},
                {"product_id": "P6", "warehouse_id": "WH3", "avg_lead_time_days": 10.0, "po_count": 3},
                # P8: no lead time
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Reorder point monitoring completed successfully. Retrieved 7 records.",
            "data": {
                "record_count": 7,
                "reorder_results": [
                    {"product_id": "P1", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": None, "configured_reorder_level": None, "target_stock_level": None, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": None, "preventive_reorder_threshold": None, "effective_reorder_point": None, "status": "insufficient_data", "insufficient_data_reason": "missing_policy"},
                    {"product_id": "P2", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 0, "configured_reorder_level": 0, "target_stock_level": 0, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": None, "preventive_reorder_threshold": None, "effective_reorder_point": None, "status": "insufficient_data", "insufficient_data_reason": "invalid_policy"},
                    {"product_id": "P3", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 200, "average_daily_demand": None, "demand_classification": "insufficient_data", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": None, "preventive_reorder_threshold": None, "effective_reorder_point": None, "status": "insufficient_data", "insufficient_data_reason": "missing_sales_data"},
                    {"product_id": "P4", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 200, "average_daily_demand": 0, "demand_classification": "insufficient_data", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": None, "preventive_reorder_threshold": None, "effective_reorder_point": None, "status": "insufficient_data", "insufficient_data_reason": "no_sales"},
                    {"product_id": "P5", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 200, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 6.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 22.0, "preventive_reorder_threshold": None, "effective_reorder_point": 22.0, "status": "healthy", "insufficient_data_reason": None},
                    {"product_id": "P6", "warehouse_id": "WH2", "as_of_date": "2026-03-15", "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 200, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 9.0, "lead_time_source": "product_historical_po", "calculated_reorder_point": 28.0, "preventive_reorder_threshold": None, "effective_reorder_point": 28.0, "status": "healthy", "insufficient_data_reason": None},
                    {"product_id": "P8", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 200, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": None, "lead_time_source": None, "calculated_reorder_point": None, "preventive_reorder_threshold": None, "effective_reorder_point": None, "status": "insufficient_data", "insufficient_data_reason": "missing_lead_time"},
                ],
            },
            "metrics": {"record_count": 7},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc("SC_CAP05_MISSING_POLICY", "BA_CAP05_MISSING_DATA_AND_LEADTIME_FALLBACK", "EXEC_14A", "reorder_point_monitoring", "option_b", "missing replenishment policy -> missing_policy", ("P1@WH1",)),
            _sc("SC_CAP05_INVALID_ALL_ZERO_POLICY", "BA_CAP05_MISSING_DATA_AND_LEADTIME_FALLBACK", "EXEC_14A", "reorder_point_monitoring", "option_b", "all-zero inactive policy -> invalid_policy", ("P2@WH1",)),
            _sc("SC_CAP05_MISSING_SALES", "BA_CAP05_MISSING_DATA_AND_LEADTIME_FALLBACK", "EXEC_14A", "reorder_point_monitoring", "option_b", "missing sales records -> missing_sales_data, avg_demand=None", ("P3@WH1",)),
            _sc("SC_CAP05_NO_SALES", "BA_CAP05_MISSING_DATA_AND_LEADTIME_FALLBACK", "EXEC_14A", "reorder_point_monitoring", "option_b", "explicit zero sales -> no_sales, avg_demand=0", ("P4@WH1",)),
            _sc("SC_CAP05_LT_PAIR_PRECEDENCE", "BA_CAP05_MISSING_DATA_AND_LEADTIME_FALLBACK", "EXEC_14A", "reorder_point_monitoring", "option_b", "pair historical PO lead time takes precedence over product average", ("P5@WH1",)),
            _sc("SC_CAP05_LT_PRODUCT_WEIGHTED_FALLBACK", "BA_CAP05_MISSING_DATA_AND_LEADTIME_FALLBACK", "EXEC_14A", "reorder_point_monitoring", "option_b", "PO-count weighted product historical lead-time fallback", ("P6@WH2",)),
            _sc("SC_CAP05_LT_NONE_MISSING", "BA_CAP05_MISSING_DATA_AND_LEADTIME_FALLBACK", "EXEC_14A", "reorder_point_monitoring", "option_b", "no historical lead time and no caller default -> missing_lead_time", ("P8@WH1",)),
        ),
    )

    exec_14b = BusinessAccuracyExecution(
        execution_id="EXEC_14B",
        parent_scenario_id="BA_CAP05_MISSING_DATA_AND_LEADTIME_FALLBACK",
        capability="reorder_point_monitoring",
        expected_tool="reorder_point_monitoring_tool",
        contract_option="option_b",
        task_description="Monitor reorder points with caller default lead time.",
        tool_args={"analysis_period_days": 30, "default_lead_time_days": 8.0},
        repository_fixtures={
            "latest_snapshots": [
                {"product_id": "P7", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
            ],
            "replenishment_policies": [
                {"product_id": "P7", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 200},
            ],
            "sales_history": [_single_day_sale("P7", "WH1", _D0, 60.0)],
            "open_incoming_shipments": [],
            "historical_lead_times": [],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Reorder point monitoring completed successfully. Retrieved 1 records.",
            "data": {
                "record_count": 1,
                "reorder_results": [
                    {"product_id": "P7", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 200, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 8.0, "lead_time_source": "caller_default", "calculated_reorder_point": 26.0, "preventive_reorder_threshold": None, "effective_reorder_point": 26.0, "status": "healthy", "insufficient_data_reason": None},
                ],
            },
            "metrics": {"record_count": 1},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc("SC_CAP05_LT_CALLER_DEFAULT_FALLBACK", "BA_CAP05_MISSING_DATA_AND_LEADTIME_FALLBACK", "EXEC_14B", "reorder_point_monitoring", "option_b", "caller_default lead time applied when no historical PO exists", ("P7@WH1",)),
        ),
    )

    # ---- EXEC_15A .. EXEC_18: Capability 6 (inventory_risk_assessment) ----
    exec_15a = BusinessAccuracyExecution(
        execution_id="EXEC_15A",
        parent_scenario_id="BA_CAP06_FULL_SCORING_AND_CRITICAL_FLOOR",
        capability="inventory_risk_assessment",
        expected_tool="inventory_risk_assessment_tool",
        contract_option="option_b",
        task_description="Assess multi-dimensional inventory risk and critical floor.",
        tool_args={"analysis_period_days": 30, "minimum_confidence": 0.5},
        repository_fixtures={
            "latest_snapshots": [
                {"product_id": "P1", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 20, "reserved_quantity": 0},
                {"product_id": "P2", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 20, "reserved_quantity": 0},
                {"product_id": "P3", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 40, "reserved_quantity": 0},
                {"product_id": "P4", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 200, "reserved_quantity": 0},
                {"product_id": "P5", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P6", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P7", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
            ],
            "replenishment_policies": [
                {"product_id": "P1", "warehouse_id": "WH1", "safety_stock": 20, "target_stock_level": 100},
                {"product_id": "P2", "warehouse_id": "WH1", "safety_stock": 20, "target_stock_level": 10},
                {"product_id": "P3", "warehouse_id": "WH1", "safety_stock": 10, "target_stock_level": 44},
                # P4: no policy
                {"product_id": "P5", "warehouse_id": "WH1", "safety_stock": 10, "target_stock_level": 55},
                {"product_id": "P6", "warehouse_id": "WH1", "safety_stock": 10, "target_stock_level": 55},
                {"product_id": "P7", "warehouse_id": "WH1", "safety_stock": 10, "target_stock_level": 30},
            ],
            "product_active_flags": [
                {"product_id": f"P{i}", "is_active": True} for i in range(1, 8)
            ],
            "sales_history": (
                _constant_daily_sales("P1", "WH1", _D0, 30, 1.0)
                + [_single_day_sale("P2", "WH1", _D0, 3.0)]
                + _constant_daily_sales("P3", "WH1", _D0, 30, 4.0)
                + _constant_daily_sales("P4", "WH1", _D0, 30, 1.0)
                + _constant_daily_sales("P5", "WH1", _D0, 30, 5.0)
                + _constant_daily_sales("P6", "WH1", _D0, 30, 5.0)
                + _constant_daily_sales("P7", "WH1", _D0, 30, 5.0)
            ),
            "snapshot_coverage_counts": [
                {"product_id": "P1", "warehouse_id": "WH1", "snapshot_days_count": 30},
                {"product_id": "P2", "warehouse_id": "WH1", "snapshot_days_count": 30},
                {"product_id": "P3", "warehouse_id": "WH1", "snapshot_days_count": 30},
                {"product_id": "P4", "warehouse_id": "WH1", "snapshot_days_count": 10},
                {"product_id": "P5", "warehouse_id": "WH1", "snapshot_days_count": 10},
                {"product_id": "P6", "warehouse_id": "WH1", "snapshot_days_count": 10},
                {"product_id": "P7", "warehouse_id": "WH1", "snapshot_days_count": 10},
            ],
            "open_incoming_shipments": [
                # P3: arrives day 5 (2026-03-20), prevents stockout; ratio=120/160=0.75 -> inc=25
                {"product_id": "P3", "warehouse_id": "WH1", "expected_arrival_date": date(2026, 3, 20), "status": "in_transit", "ordered_quantity": 120, "received_quantity": 0},
                # P6: arrives day 15 (2026-03-30), after day-10 stockout; ratio=60/110=0.545 -> inc=25
                {"product_id": "P6", "warehouse_id": "WH1", "expected_arrival_date": date(2026, 3, 30), "status": "pending", "ordered_quantity": 60, "received_quantity": 0},
            ],
            "historical_po_supplier_stats": [
                {"product_id": "P1", "warehouse_id": "WH1", "supplier_count": 2, "po_count": 3, "lead_time_po_count": 3, "avg_lead_time_days": 5.0, "lead_time_std": 0.0},
                {"product_id": "P2", "warehouse_id": "WH1", "supplier_count": 1, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 2.5},
                # P3: no historical POs
                {"product_id": "P4", "warehouse_id": "WH1", "supplier_count": 2, "po_count": 3, "lead_time_po_count": 3, "avg_lead_time_days": 5.0, "lead_time_std": 0.0},
                {"product_id": "P5", "warehouse_id": "WH1", "supplier_count": 1, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 0.0},
                {"product_id": "P6", "warehouse_id": "WH1", "supplier_count": 2, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 1.0},
                {"product_id": "P7", "warehouse_id": "WH1", "supplier_count": 1, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 2.5},
            ],
            "warehouse_capacity_usage": [
                {"warehouse_id": "WH1", "warehouse_name": "WH1", "storage_capacity_m3": 1000.0, "stocked_sku_count": 7, "missing_volume_stocked_sku_count": 0, "used_volume_m3": 200.0},
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Inventory risk assessment completed successfully. Evaluated 7 records across 1 warehouses (2 critical, 2 high, 2 medium, 1 low, 0 insufficient_data).",
            "data": {
                "record_count": 7,
                "risk_assessment_period_days": 30,
                "warehouse_capacity_summary": [
                    {"warehouse_id": "WH1", "warehouse_name": "WH1", "used_volume_m3": 200.0, "storage_capacity_m3": 1000.0, "utilization_pct": 20.0, "warehouse_capacity_score": 0, "status": "low", "scope": "warehouse_level"},
                ],
                "risk_results": [
                    {"product_id": "P1", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 20, "stockout_risk_score": 85, "overstock_risk_score": 0, "demand_uncertainty_score": 0, "supplier_dependency_score": 0, "warehouse_capacity_score": 0, "weighted_risk_score": 33.06, "overall_risk_score": 75.0, "critical_dimension_detected": True, "critical_floor_applied": True, "status": "critical", "primary_risk_driver": "stockout_risk", "data_confidence": 1.0, "confidence_level": "high", "missing_dimensions": [], "risk_factors": {"overstock": {"policy_overstock_score": 0, "demand_overstock_score": 0, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": 0, "lead_time_variability_score": 0, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P2", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 20, "stockout_risk_score": 85, "overstock_risk_score": 90, "demand_uncertainty_score": 90, "supplier_dependency_score": 75, "warehouse_capacity_score": 0, "weighted_risk_score": 85.56, "overall_risk_score": 85.56, "critical_dimension_detected": True, "critical_floor_applied": False, "status": "critical", "primary_risk_driver": "overstock_risk", "data_confidence": 1.0, "confidence_level": "high", "missing_dimensions": [], "risk_factors": {"overstock": {"policy_overstock_score": 80, "demand_overstock_score": 75, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": 40, "lead_time_variability_score": 35, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P3", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 40, "stockout_risk_score": 35, "overstock_risk_score": 25, "demand_uncertainty_score": 0, "supplier_dependency_score": 25, "warehouse_capacity_score": 0, "weighted_risk_score": 24.72, "overall_risk_score": 24.72, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "low", "primary_risk_driver": "stockout_risk", "data_confidence": 1.0, "confidence_level": "high", "missing_dimensions": [], "risk_factors": {"overstock": {"policy_overstock_score": 25, "demand_overstock_score": 0, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": None, "lead_time_variability_score": None, "incoming_order_dependency_score": 25}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P4", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 200, "stockout_risk_score": 0, "overstock_risk_score": 75, "demand_uncertainty_score": None, "supplier_dependency_score": 0, "warehouse_capacity_score": 0, "weighted_risk_score": 25.0, "overall_risk_score": 25.0, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "medium", "primary_risk_driver": "overstock_risk", "data_confidence": 0.83, "confidence_level": "high", "missing_dimensions": ["demand_uncertainty"], "risk_factors": {"overstock": {"policy_overstock_score": None, "demand_overstock_score": 75, "target_policy_status": "missing_or_invalid"}, "supplier_dependency": {"supplier_concentration_score": 0, "lead_time_variability_score": 0, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P5", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 50, "stockout_risk_score": 70, "overstock_risk_score": 25, "demand_uncertainty_score": None, "supplier_dependency_score": 40, "warehouse_capacity_score": 0, "weighted_risk_score": 49.0, "overall_risk_score": 49.0, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "medium", "primary_risk_driver": "stockout_risk", "data_confidence": 0.83, "confidence_level": "high", "missing_dimensions": ["demand_uncertainty"], "risk_factors": {"overstock": {"policy_overstock_score": 25, "demand_overstock_score": 0, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": 40, "lead_time_variability_score": 0, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P6", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 50, "stockout_risk_score": 70, "overstock_risk_score": 25, "demand_uncertainty_score": None, "supplier_dependency_score": 45, "warehouse_capacity_score": 0, "weighted_risk_score": 50.0, "overall_risk_score": 50.0, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "high", "primary_risk_driver": "stockout_risk", "data_confidence": 0.83, "confidence_level": "high", "missing_dimensions": ["demand_uncertainty"], "risk_factors": {"overstock": {"policy_overstock_score": 25, "demand_overstock_score": 0, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": 0, "lead_time_variability_score": 20, "incoming_order_dependency_score": 25}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P7", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 50, "stockout_risk_score": 70, "overstock_risk_score": 80, "demand_uncertainty_score": None, "supplier_dependency_score": 75, "warehouse_capacity_score": 0, "weighted_risk_score": 74.33, "overall_risk_score": 74.33, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "high", "primary_risk_driver": "overstock_risk", "data_confidence": 0.83, "confidence_level": "high", "missing_dimensions": ["demand_uncertainty"], "risk_factors": {"overstock": {"policy_overstock_score": 80, "demand_overstock_score": 0, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": 40, "lead_time_variability_score": 35, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                ],
            },
            "metrics": {"record_count": 7, "critical_count": 2, "high_count": 2, "medium_count": 2, "low_count": 1, "insufficient_data_count": 0, "warehouses_assessed": 1, "high_pressure_warehouses": 0, "max_warehouse_utilization_pct": 20.0},
            "findings": [
                {"title": "Critical Product Inventory Risk Detected", "description": "2 product-warehouse pair(s) classified as critical product-level risk.", "evidence": ["P1 @ WH1: overall_risk_score=75.0 (weighted=33.06, critical_floor_applied=True, primary_driver=stockout_risk)", "P2 @ WH1: overall_risk_score=85.56 (weighted=85.56, critical_floor_applied=False, primary_driver=overstock_risk)"]},
                {"title": "High Product Inventory Risk Detected", "description": "2 product-warehouse pair(s) exhibit high product-level risk.", "evidence": ["P6 @ WH1: overall_risk_score=50.0, primary_driver=stockout_risk", "P7 @ WH1: overall_risk_score=74.33, primary_driver=overstock_risk"]},
            ],
            "risks": [
                "2 product-warehouse pair(s) are at critical product-level inventory risk.",
                "2 product-warehouse pair(s) exhibit high product-level inventory risk.",
            ],
            "recommendations": [
                {"action": "Prioritize urgent replenishment review for critical stockout-risk SKUs.", "reason": "Critical stockout exposure risks immediate lost sales and fulfillment disruption.", "priority": "high"},
                {"action": "Review critical overstock SKUs for markdowns, transfers, or replenishment holds.", "reason": "Excess inventory ties up working capital and increases holding costs.", "priority": "high"},
            ],
            "assumptions": list(cap6_assumptions),
            "errors": [],
        },
        expected_recommendation_classes=(
            "CAP6_CRITICAL_STOCKOUT_REVIEW",
            "CAP6_CRITICAL_OVERSTOCK_REVIEW",
        ),
        subcases=(
            _sc("SC_CAP06_CRIT_DIM_EXACT_85_FLOOR_TRUE", "BA_CAP06_FULL_SCORING_AND_CRITICAL_FLOOR", "EXEC_15A", "inventory_risk_assessment", "option_b", "dim>=85 with weighted<75 triggers critical floor to 75.0", ("P1@WH1",)),
            _sc("SC_CAP06_CRIT_DIM_EXACT_85_FLOOR_FALSE", "BA_CAP06_FULL_SCORING_AND_CRITICAL_FLOOR", "EXEC_15A", "inventory_risk_assessment", "option_b", "dim>=85 with weighted>=75 sets critical_floor_applied=False", ("P2@WH1",)),
            _sc("SC_CAP06_SCORE_BELOW_25", "BA_CAP06_FULL_SCORING_AND_CRITICAL_FLOOR", "EXEC_15A", "inventory_risk_assessment", "option_b", "weighted 24.72 < 25 -> low", ("P3@WH1",)),
            _sc("SC_CAP06_SCORE_EXACT_25", "BA_CAP06_FULL_SCORING_AND_CRITICAL_FLOOR", "EXEC_15A", "inventory_risk_assessment", "option_b", "weighted 25.00 == 25 -> medium", ("P4@WH1",)),
            _sc("SC_CAP06_SCORE_BELOW_50", "BA_CAP06_FULL_SCORING_AND_CRITICAL_FLOOR", "EXEC_15A", "inventory_risk_assessment", "option_b", "weighted 49.00 < 50 -> medium", ("P5@WH1",)),
            _sc("SC_CAP06_SCORE_EXACT_50", "BA_CAP06_FULL_SCORING_AND_CRITICAL_FLOOR", "EXEC_15A", "inventory_risk_assessment", "option_b", "weighted 50.00 == 50 -> high", ("P6@WH1",)),
            _sc("SC_CAP06_SCORE_BELOW_75", "BA_CAP06_FULL_SCORING_AND_CRITICAL_FLOOR", "EXEC_15A", "inventory_risk_assessment", "option_b", "weighted 74.33 < 75 -> high", ("P7@WH1",)),
            _sc("SC_CAP06_RECS_STOCKOUT_AND_OVERSTOCK", "BA_CAP06_FULL_SCORING_AND_CRITICAL_FLOOR", "EXEC_15A", "inventory_risk_assessment", "option_b", "emits both critical stockout and overstock recommendations", ("P1@WH1", "P2@WH1"), check_recommendations=True, check_findings=True),
        ),
    )

    exec_15b = BusinessAccuracyExecution(
        execution_id="EXEC_15B",
        parent_scenario_id="BA_CAP06_FULL_SCORING_AND_CRITICAL_FLOOR",
        capability="inventory_risk_assessment",
        expected_tool="inventory_risk_assessment_tool",
        contract_option="option_b",
        task_description="Assess inventory risk at exact weighted score 75.0 without critical floor.",
        tool_args={"analysis_period_days": 30, "minimum_confidence": 0.15},
        repository_fixtures={
            "latest_snapshots": [
                {"product_id": "P8", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
            ],
            "replenishment_policies": [],
            "product_active_flags": [{"product_id": "P8", "is_active": True}],
            "sales_history": [],
            "snapshot_coverage_counts": [],
            "open_incoming_shipments": [],
            "historical_po_supplier_stats": [
                {"product_id": "P8", "warehouse_id": "WH1", "supplier_count": 1, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 2.5},
            ],
            "warehouse_capacity_usage": [
                {"warehouse_id": "WH1", "warehouse_name": "WH1", "storage_capacity_m3": 1000.0, "stocked_sku_count": 1, "missing_volume_stocked_sku_count": 0, "used_volume_m3": 200.0},
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Inventory risk assessment completed successfully. Evaluated 1 records across 1 warehouses (1 critical, 0 high, 0 medium, 0 low, 0 insufficient_data).",
            "data": {
                "record_count": 1,
                "risk_assessment_period_days": 30,
                "warehouse_capacity_summary": [
                    {"warehouse_id": "WH1", "warehouse_name": "WH1", "used_volume_m3": 200.0, "storage_capacity_m3": 1000.0, "utilization_pct": 20.0, "warehouse_capacity_score": 0, "status": "low", "scope": "warehouse_level"},
                ],
                "risk_results": [
                    {"product_id": "P8", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 50, "stockout_risk_score": None, "overstock_risk_score": None, "demand_uncertainty_score": None, "supplier_dependency_score": 75, "warehouse_capacity_score": 0, "weighted_risk_score": 75.0, "overall_risk_score": 75.0, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "critical", "primary_risk_driver": "supplier_dependency", "data_confidence": 0.17, "confidence_level": "low", "missing_dimensions": ["stockout_risk", "overstock_risk", "demand_uncertainty"], "risk_factors": {"overstock": {"policy_overstock_score": None, "demand_overstock_score": None, "target_policy_status": "missing_or_invalid"}, "supplier_dependency": {"supplier_concentration_score": 40, "lead_time_variability_score": 35, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                ],
            },
            "metrics": {"record_count": 1, "critical_count": 1, "high_count": 0, "medium_count": 0, "low_count": 0, "insufficient_data_count": 0, "warehouses_assessed": 1, "high_pressure_warehouses": 0, "max_warehouse_utilization_pct": 20.0},
            "findings": [
                {"title": "Critical Product Inventory Risk Detected", "description": "1 product-warehouse pair(s) classified as critical product-level risk.", "evidence": ["P8 @ WH1: overall_risk_score=75.0 (weighted=75.0, critical_floor_applied=False, primary_driver=supplier_dependency)"]},
            ],
            "risks": ["1 product-warehouse pair(s) are at critical product-level inventory risk."],
            "recommendations": [],
            "assumptions": list(cap6_assumptions),
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc("SC_CAP06_SCORE_EXACT_75_NO_FLOOR", "BA_CAP06_FULL_SCORING_AND_CRITICAL_FLOOR", "EXEC_15B", "inventory_risk_assessment", "option_b", "weighted 75.00 == 75 without dim>=85 -> critical, floor=False", ("P8@WH1",)),
        ),
    )

    exec_16 = BusinessAccuracyExecution(
        execution_id="EXEC_16",
        parent_scenario_id="BA_CAP06_WAREHOUSE_ISOLATION_AND_COMBINED_FLAG",
        capability="inventory_risk_assessment",
        expected_tool="inventory_risk_assessment_tool",
        contract_option="option_b",
        task_description="Assess warehouse capacity isolation and combined overstock pressure.",
        tool_args={"analysis_period_days": 30, "minimum_confidence": 0.5},
        repository_fixtures={
            "latest_snapshots": [
                {"product_id": "P1", "warehouse_id": "WH_CRIT", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P2", "warehouse_id": "WH_EXACT_85", "snapshot_date": _D0, "on_hand_quantity": 125, "reserved_quantity": 0},
                {"product_id": "P3", "warehouse_id": "WH_EXACT_85", "snapshot_date": _D0, "on_hand_quantity": 95, "reserved_quantity": 0},
                {"product_id": "P4", "warehouse_id": "WH_BELOW_85", "snapshot_date": _D0, "on_hand_quantity": 125, "reserved_quantity": 0},
                {"product_id": "P5", "warehouse_id": "WH_CRIT", "snapshot_date": _D0, "on_hand_quantity": 120, "reserved_quantity": 0},
            ],
            "replenishment_policies": [
                {"product_id": "P1", "warehouse_id": "WH_CRIT", "safety_stock": 5, "target_stock_level": 100},
                # P2: no policy (demand overstock=55)
                {"product_id": "P3", "warehouse_id": "WH_EXACT_85", "safety_stock": 5, "target_stock_level": 100},
                # P4: no policy (demand overstock=55)
                {"product_id": "P5", "warehouse_id": "WH_CRIT", "safety_stock": 5, "target_stock_level": 100},
            ],
            "product_active_flags": [
                {"product_id": f"P{i}", "is_active": True} for i in range(1, 6)
            ],
            "sales_history": (
                _constant_daily_sales("P1", "WH_CRIT", _D0, 30, 1.0)
                + _constant_daily_sales("P2", "WH_EXACT_85", _D0, 30, 1.0)
                + _constant_daily_sales("P3", "WH_EXACT_85", _D0, 30, 1.0)
                + _constant_daily_sales("P4", "WH_BELOW_85", _D0, 30, 1.0)
                + _constant_daily_sales("P5", "WH_CRIT", _D0, 30, 1.5)
            ),
            "snapshot_coverage_counts": [
                {"product_id": "P1", "warehouse_id": "WH_CRIT", "snapshot_days_count": 30},
                {"product_id": "P2", "warehouse_id": "WH_EXACT_85", "snapshot_days_count": 30},
                {"product_id": "P3", "warehouse_id": "WH_EXACT_85", "snapshot_days_count": 30},
                {"product_id": "P4", "warehouse_id": "WH_BELOW_85", "snapshot_days_count": 30},
                {"product_id": "P5", "warehouse_id": "WH_CRIT", "snapshot_days_count": 30},
            ],
            "open_incoming_shipments": [],
            "historical_po_supplier_stats": [
                {"product_id": "P1", "warehouse_id": "WH_CRIT", "supplier_count": 2, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 0.0},
                {"product_id": "P2", "warehouse_id": "WH_EXACT_85", "supplier_count": 2, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 0.0},
                {"product_id": "P3", "warehouse_id": "WH_EXACT_85", "supplier_count": 2, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 0.0},
                {"product_id": "P4", "warehouse_id": "WH_BELOW_85", "supplier_count": 2, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 0.0},
                {"product_id": "P5", "warehouse_id": "WH_CRIT", "supplier_count": 2, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 0.0},
            ],
            "warehouse_capacity_usage": [
                {"warehouse_id": "WH_CRIT", "warehouse_name": "WH_CRIT", "storage_capacity_m3": 1000.0, "stocked_sku_count": 2, "missing_volume_stocked_sku_count": 0, "used_volume_m3": 960.0},
                {"warehouse_id": "WH_EXACT_85", "warehouse_name": "WH_EXACT_85", "storage_capacity_m3": 1000.0, "stocked_sku_count": 2, "missing_volume_stocked_sku_count": 0, "used_volume_m3": 850.0},
                {"warehouse_id": "WH_BELOW_85", "warehouse_name": "WH_BELOW_85", "storage_capacity_m3": 1000.0, "stocked_sku_count": 1, "missing_volume_stocked_sku_count": 0, "used_volume_m3": 849.9},
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Inventory risk assessment completed successfully. Evaluated 5 records across 3 warehouses (0 critical, 0 high, 0 medium, 5 low, 0 insufficient_data).",
            "data": {
                "record_count": 5,
                "risk_assessment_period_days": 30,
                "warehouse_capacity_summary": [
                    {"warehouse_id": "WH_CRIT", "warehouse_name": "WH_CRIT", "used_volume_m3": 960.0, "storage_capacity_m3": 1000.0, "utilization_pct": 96.0, "warehouse_capacity_score": 100, "status": "critical", "scope": "warehouse_level"},
                    {"warehouse_id": "WH_EXACT_85", "warehouse_name": "WH_EXACT_85", "used_volume_m3": 850.0, "storage_capacity_m3": 1000.0, "utilization_pct": 85.0, "warehouse_capacity_score": 75, "status": "high", "scope": "warehouse_level"},
                    {"warehouse_id": "WH_BELOW_85", "warehouse_name": "WH_BELOW_85", "used_volume_m3": 849.9, "storage_capacity_m3": 1000.0, "utilization_pct": 84.99, "warehouse_capacity_score": 45, "status": "medium", "scope": "warehouse_level"},
                ],
                "risk_results": [
                    {"product_id": "P1", "warehouse_id": "WH_CRIT", "as_of_date": "2026-03-15", "available_quantity": 50, "stockout_risk_score": 0, "overstock_risk_score": 0, "demand_uncertainty_score": 0, "supplier_dependency_score": 0, "warehouse_capacity_score": 100, "weighted_risk_score": 0.0, "overall_risk_score": 0.0, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "low", "primary_risk_driver": None, "data_confidence": 1.0, "confidence_level": "high", "missing_dimensions": [], "risk_factors": {"overstock": {"policy_overstock_score": 0, "demand_overstock_score": 0, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": 0, "lead_time_variability_score": 0, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 96.0, "warehouse_capacity_score": 100, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P2", "warehouse_id": "WH_EXACT_85", "as_of_date": "2026-03-15", "available_quantity": 125, "stockout_risk_score": 0, "overstock_risk_score": 55, "demand_uncertainty_score": 0, "supplier_dependency_score": 0, "warehouse_capacity_score": 75, "weighted_risk_score": 15.28, "overall_risk_score": 15.28, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "low", "primary_risk_driver": "overstock_risk", "data_confidence": 1.0, "confidence_level": "high", "missing_dimensions": [], "risk_factors": {"overstock": {"policy_overstock_score": None, "demand_overstock_score": 55, "target_policy_status": "missing_or_invalid"}, "supplier_dependency": {"supplier_concentration_score": 0, "lead_time_variability_score": 0, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 85.0, "warehouse_capacity_score": 75, "combined_overstock_capacity_pressure": True}}},
                    {"product_id": "P3", "warehouse_id": "WH_EXACT_85", "as_of_date": "2026-03-15", "available_quantity": 95, "stockout_risk_score": 0, "overstock_risk_score": 25, "demand_uncertainty_score": 0, "supplier_dependency_score": 0, "warehouse_capacity_score": 75, "weighted_risk_score": 6.94, "overall_risk_score": 6.94, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "low", "primary_risk_driver": "overstock_risk", "data_confidence": 1.0, "confidence_level": "high", "missing_dimensions": [], "risk_factors": {"overstock": {"policy_overstock_score": 25, "demand_overstock_score": 0, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": 0, "lead_time_variability_score": 0, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 85.0, "warehouse_capacity_score": 75, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P4", "warehouse_id": "WH_BELOW_85", "as_of_date": "2026-03-15", "available_quantity": 125, "stockout_risk_score": 0, "overstock_risk_score": 55, "demand_uncertainty_score": 0, "supplier_dependency_score": 0, "warehouse_capacity_score": 45, "weighted_risk_score": 15.28, "overall_risk_score": 15.28, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "low", "primary_risk_driver": "overstock_risk", "data_confidence": 1.0, "confidence_level": "high", "missing_dimensions": [], "risk_factors": {"overstock": {"policy_overstock_score": None, "demand_overstock_score": 55, "target_policy_status": "missing_or_invalid"}, "supplier_dependency": {"supplier_concentration_score": 0, "lead_time_variability_score": 0, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 84.99, "warehouse_capacity_score": 45, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P5", "warehouse_id": "WH_CRIT", "as_of_date": "2026-03-15", "available_quantity": 120, "stockout_risk_score": 0, "overstock_risk_score": 65, "demand_uncertainty_score": 0, "supplier_dependency_score": 0, "warehouse_capacity_score": 100, "weighted_risk_score": 18.06, "overall_risk_score": 18.06, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "low", "primary_risk_driver": "overstock_risk", "data_confidence": 1.0, "confidence_level": "high", "missing_dimensions": [], "risk_factors": {"overstock": {"policy_overstock_score": 65, "demand_overstock_score": 0, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": 0, "lead_time_variability_score": 0, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 96.0, "warehouse_capacity_score": 100, "combined_overstock_capacity_pressure": True}}},
                ],
            },
            "metrics": {"record_count": 5, "critical_count": 0, "high_count": 0, "medium_count": 0, "low_count": 5, "insufficient_data_count": 0, "warehouses_assessed": 3, "high_pressure_warehouses": 2, "max_warehouse_utilization_pct": 96.0},
            "findings": [
                {"title": "Warehouse Capacity Pressure Detected", "description": "2 warehouse(s) exceed 85% physical storage utilization.", "evidence": ["WH_CRIT: utilization=96.0%, score=100 (scope=warehouse_level)", "WH_EXACT_85: utilization=85.0%, score=75 (scope=warehouse_level)"]},
                {"title": "Combined Overstock and Warehouse Capacity Pressure", "description": "2 overstocked SKU-warehouse pair(s) sit in high-pressure warehouse(s).", "evidence": ["P2 @ WH_EXACT_85: overstock_risk_score=55, warehouse_utilization=85.0%", "P5 @ WH_CRIT: overstock_risk_score=65, warehouse_utilization=96.0%"]},
            ],
            "risks": ["2 warehouse(s) face high or critical physical storage capacity pressure."],
            "recommendations": [
                {"action": "De-prioritize incoming restocks and clear overstocked SKUs in capacity-constrained warehouses.", "reason": "Overstocked items are occupying scarce space in warehouses above 85% utilization.", "priority": "high"},
            ],
            "assumptions": list(cap6_assumptions),
            "errors": [],
        },
        expected_recommendation_classes=("CAP6_COMBINED_OVERSTOCK_CAPACITY",),
        subcases=(
            _sc("SC_CAP06_LOW_SKU_IN_CRITICAL_WH", "BA_CAP06_WAREHOUSE_ISOLATION_AND_COMBINED_FLAG", "EXEC_16", "inventory_risk_assessment", "option_b", "critical warehouse does not elevate low-risk product overall score", ("P1@WH_CRIT",), summary_record_keys=("WH_CRIT",)),
            _sc("SC_CAP06_COMBINED_EXACT_55_AND_75", "BA_CAP06_WAREHOUSE_ISOLATION_AND_COMBINED_FLAG", "EXEC_16", "inventory_risk_assessment", "option_b", "overstock==55 and warehouse==75 sets combined_overstock_capacity_pressure=True", ("P2@WH_EXACT_85",), summary_record_keys=("WH_EXACT_85",), check_recommendations=True),
            _sc("SC_CAP06_COMBINED_BELOW_OVERSTOCK_25_AND_75", "BA_CAP06_WAREHOUSE_ISOLATION_AND_COMBINED_FLAG", "EXEC_16", "inventory_risk_assessment", "option_b", "overstock==25 < 55 in high-pressure warehouse -> combined=False", ("P3@WH_EXACT_85",)),
            _sc("SC_CAP06_COMBINED_55_AND_BELOW_WH_45", "BA_CAP06_WAREHOUSE_ISOLATION_AND_COMBINED_FLAG", "EXEC_16", "inventory_risk_assessment", "option_b", "overstock==55 in medium warehouse (45 < 75) -> combined=False", ("P4@WH_BELOW_85",), summary_record_keys=("WH_BELOW_85",)),
            _sc("SC_CAP06_COMBINED_ABOVE_65_AND_100", "BA_CAP06_WAREHOUSE_ISOLATION_AND_COMBINED_FLAG", "EXEC_16", "inventory_risk_assessment", "option_b", "overstock==65 in critical warehouse (100) -> combined=True", ("P5@WH_CRIT",)),
        ),
    )

    exec_17a = BusinessAccuracyExecution(
        execution_id="EXEC_17A",
        parent_scenario_id="BA_CAP06_LOW_CONFIDENCE_WITH_AND_WITHOUT_CRITICAL",
        capability="inventory_risk_assessment",
        expected_tool="inventory_risk_assessment_tool",
        contract_option="option_b",
        task_description="Assess inventory risk confidence boundaries with and without critical dimensions.",
        tool_args={"analysis_period_days": 30, "minimum_confidence": 0.5},
        repository_fixtures={
            "latest_snapshots": [
                {"product_id": "P1", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 120, "reserved_quantity": 0},
                {"product_id": "P2", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 20, "reserved_quantity": 0},
                {"product_id": "P4", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P5", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
            ],
            "replenishment_policies": [
                {"product_id": "P1", "warehouse_id": "WH1", "safety_stock": 10, "target_stock_level": 100},
                {"product_id": "P2", "warehouse_id": "WH1", "safety_stock": 20, "target_stock_level": None},
                {"product_id": "P4", "warehouse_id": "WH1", "safety_stock": 10, "target_stock_level": 100},
                {"product_id": "P5", "warehouse_id": "WH1", "safety_stock": 10, "target_stock_level": 100},
            ],
            "product_active_flags": [
                {"product_id": pid, "is_active": True} for pid in ("P1", "P2", "P4", "P5")
            ],
            "sales_history": (
                _constant_daily_sales("P4", "WH1", _D0, 30, 1.0)
                + _constant_daily_sales("P5", "WH1", _D0, 30, 1.0)
            ),
            "snapshot_coverage_counts": [
                {"product_id": "P4", "warehouse_id": "WH1", "snapshot_days_count": 10},
                {"product_id": "P5", "warehouse_id": "WH1", "snapshot_days_count": 10},
            ],
            "open_incoming_shipments": [],
            "historical_po_supplier_stats": [
                {"product_id": "P1", "warehouse_id": "WH1", "supplier_count": 1, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 0.0},
                {"product_id": "P5", "warehouse_id": "WH1", "supplier_count": 2, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 0.0},
            ],
            "warehouse_capacity_usage": [
                {"warehouse_id": "WH1", "warehouse_name": "WH1", "storage_capacity_m3": 1000.0, "stocked_sku_count": 4, "missing_volume_stocked_sku_count": 0, "used_volume_m3": 200.0},
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Inventory risk assessment completed successfully. Evaluated 4 records across 1 warehouses (1 critical, 0 high, 0 medium, 2 low, 1 insufficient_data).",
            "data": {
                "record_count": 4,
                "risk_assessment_period_days": 30,
                "warehouse_capacity_summary": [
                    {"warehouse_id": "WH1", "warehouse_name": "WH1", "used_volume_m3": 200.0, "storage_capacity_m3": 1000.0, "utilization_pct": 20.0, "warehouse_capacity_score": 0, "status": "low", "scope": "warehouse_level"},
                ],
                "risk_results": [
                    # Exact weighted score = (65*0.25 + 40*0.15) / 0.40 = 22.25 / 0.40 = 55.625;
                    # InventoryRiskService uses Python round(raw_weighted, 2) (round-half-to-even) -> 55.62.
                    {"product_id": "P1", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 120, "stockout_risk_score": None, "overstock_risk_score": 65, "demand_uncertainty_score": None, "supplier_dependency_score": 40, "warehouse_capacity_score": 0, "weighted_risk_score": 55.62, "overall_risk_score": None, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "insufficient_data", "primary_risk_driver": "overstock_risk", "data_confidence": 0.44, "confidence_level": "low", "missing_dimensions": ["stockout_risk", "demand_uncertainty"], "risk_factors": {"overstock": {"policy_overstock_score": 65, "demand_overstock_score": None, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": 40, "lead_time_variability_score": 0, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P2", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 20, "stockout_risk_score": 85, "overstock_risk_score": None, "demand_uncertainty_score": None, "supplier_dependency_score": None, "warehouse_capacity_score": 0, "weighted_risk_score": 85.0, "overall_risk_score": 85.0, "critical_dimension_detected": True, "critical_floor_applied": False, "status": "critical", "primary_risk_driver": "stockout_risk", "data_confidence": 0.39, "confidence_level": "low", "missing_dimensions": ["overstock_risk", "demand_uncertainty", "supplier_dependency"], "risk_factors": {"overstock": {"policy_overstock_score": None, "demand_overstock_score": None, "target_policy_status": "missing_or_invalid"}, "supplier_dependency": {"supplier_concentration_score": None, "lead_time_variability_score": None, "incoming_order_dependency_score": None}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P4", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 50, "stockout_risk_score": 0, "overstock_risk_score": 0, "demand_uncertainty_score": None, "supplier_dependency_score": None, "warehouse_capacity_score": 0, "weighted_risk_score": 0.0, "overall_risk_score": 0.0, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "low", "primary_risk_driver": None, "data_confidence": 0.67, "confidence_level": "medium", "missing_dimensions": ["demand_uncertainty", "supplier_dependency"], "risk_factors": {"overstock": {"policy_overstock_score": 0, "demand_overstock_score": 0, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": None, "lead_time_variability_score": None, "incoming_order_dependency_score": None}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P5", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 50, "stockout_risk_score": 0, "overstock_risk_score": 0, "demand_uncertainty_score": None, "supplier_dependency_score": 0, "warehouse_capacity_score": 0, "weighted_risk_score": 0.0, "overall_risk_score": 0.0, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "low", "primary_risk_driver": None, "data_confidence": 0.83, "confidence_level": "high", "missing_dimensions": ["demand_uncertainty"], "risk_factors": {"overstock": {"policy_overstock_score": 0, "demand_overstock_score": 0, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": 0, "lead_time_variability_score": 0, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                ],
            },
            "metrics": {"record_count": 4, "critical_count": 1, "high_count": 0, "medium_count": 0, "low_count": 2, "insufficient_data_count": 1, "warehouses_assessed": 1, "high_pressure_warehouses": 0, "max_warehouse_utilization_pct": 20.0},
            "findings": [
                {"title": "Critical Product Inventory Risk Detected", "description": "1 product-warehouse pair(s) classified as critical product-level risk.", "evidence": ["P2 @ WH1: overall_risk_score=85.0 (weighted=85.0, critical_floor_applied=False, primary_driver=stockout_risk)"]},
                {"title": "Incomplete Data for Subset of Products", "description": "1 product-warehouse pair(s) had insufficient product-level data confidence (< 0.5) and no critical breach.", "evidence": ["P1 @ WH1: missing=['stockout_risk', 'demand_uncertainty']"]},
            ],
            "risks": ["1 product-warehouse pair(s) are at critical product-level inventory risk."],
            "recommendations": [
                {"action": "Prioritize urgent replenishment review for critical stockout-risk SKUs.", "reason": "Critical stockout exposure risks immediate lost sales and fulfillment disruption.", "priority": "high"},
                {"action": "Verify missing sales history, policies, or PO records for products flagged with insufficient_data.", "reason": "Missing signals reduce assessment confidence and prevent full multi-dimensional risk scoring.", "priority": "medium"},
            ],
            "assumptions": list(cap6_assumptions),
            "errors": [],
        },
        expected_recommendation_classes=(
            "CAP6_CRITICAL_STOCKOUT_REVIEW",
            "CAP6_INCOMPLETE_DATA_REVIEW",
        ),
        subcases=(
            _sc("SC_CAP06_CONF_BELOW_0_5_NO_CRIT", "BA_CAP06_LOW_CONFIDENCE_WITH_AND_WITHOUT_CRITICAL", "EXEC_17A", "inventory_risk_assessment", "option_b", "confidence 0.44 < 0.5 without critical dim preserves weighted_risk_score, sets overall=None and insufficient_data", ("P1@WH1",), check_recommendations=True),
            _sc("SC_CAP06_CONF_BELOW_0_5_WITH_CRIT", "BA_CAP06_LOW_CONFIDENCE_WITH_AND_WITHOUT_CRITICAL", "EXEC_17A", "inventory_risk_assessment", "option_b", "confidence 0.39 < 0.5 with critical dim still classifies critical", ("P2@WH1",)),
            _sc("SC_CAP06_CONF_BELOW_AND_ABOVE_0_8", "BA_CAP06_LOW_CONFIDENCE_WITH_AND_WITHOUT_CRITICAL", "EXEC_17A", "inventory_risk_assessment", "option_b", "Set B boundaries around 0.80: 0.67 (medium) vs 0.83 (high)", ("P4@WH1", "P5@WH1")),
        ),
    )

    exec_17b = BusinessAccuracyExecution(
        execution_id="EXEC_17B",
        parent_scenario_id="BA_CAP06_LOW_CONFIDENCE_WITH_AND_WITHOUT_CRITICAL",
        capability="inventory_risk_assessment",
        expected_tool="inventory_risk_assessment_tool",
        contract_option="option_b",
        task_description="Assess inventory risk confidence gate at minimum_confidence=0.67.",
        tool_args={"analysis_period_days": 30, "minimum_confidence": 0.67},
        repository_fixtures={
            "latest_snapshots": [
                {"product_id": "P3a", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 20, "reserved_quantity": 0},
                {"product_id": "P3b", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
            ],
            "replenishment_policies": [
                {"product_id": "P3a", "warehouse_id": "WH1", "safety_stock": 20, "target_stock_level": None},
                {"product_id": "P3b", "warehouse_id": "WH1", "safety_stock": 10, "target_stock_level": 100},
            ],
            "product_active_flags": [
                {"product_id": "P3a", "is_active": True},
                {"product_id": "P3b", "is_active": True},
            ],
            "sales_history": _constant_daily_sales("P3b", "WH1", _D0, 30, 1.0),
            "snapshot_coverage_counts": [
                {"product_id": "P3b", "warehouse_id": "WH1", "snapshot_days_count": 10},
            ],
            "open_incoming_shipments": [],
            "historical_po_supplier_stats": [
                {"product_id": "P3a", "warehouse_id": "WH1", "supplier_count": 2, "po_count": 2, "lead_time_po_count": 2, "avg_lead_time_days": 5.0, "lead_time_std": 0.0},
            ],
            "warehouse_capacity_usage": [
                {"warehouse_id": "WH1", "warehouse_name": "WH1", "storage_capacity_m3": 1000.0, "stocked_sku_count": 2, "missing_volume_stocked_sku_count": 0, "used_volume_m3": 200.0},
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Inventory risk assessment completed successfully. Evaluated 2 records across 1 warehouses (1 critical, 0 high, 0 medium, 1 low, 0 insufficient_data).",
            "data": {
                "record_count": 2,
                "risk_assessment_period_days": 30,
                "warehouse_capacity_summary": [
                    {"warehouse_id": "WH1", "warehouse_name": "WH1", "used_volume_m3": 200.0, "storage_capacity_m3": 1000.0, "utilization_pct": 20.0, "warehouse_capacity_score": 0, "status": "low", "scope": "warehouse_level"},
                ],
                "risk_results": [
                    {"product_id": "P3a", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 20, "stockout_risk_score": 85, "overstock_risk_score": None, "demand_uncertainty_score": None, "supplier_dependency_score": 0, "warehouse_capacity_score": 0, "weighted_risk_score": 59.5, "overall_risk_score": 75.0, "critical_dimension_detected": True, "critical_floor_applied": True, "status": "critical", "primary_risk_driver": "stockout_risk", "data_confidence": 0.56, "confidence_level": "medium", "missing_dimensions": ["overstock_risk", "demand_uncertainty"], "risk_factors": {"overstock": {"policy_overstock_score": None, "demand_overstock_score": None, "target_policy_status": "missing_or_invalid"}, "supplier_dependency": {"supplier_concentration_score": 0, "lead_time_variability_score": 0, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P3b", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 50, "stockout_risk_score": 0, "overstock_risk_score": 0, "demand_uncertainty_score": None, "supplier_dependency_score": None, "warehouse_capacity_score": 0, "weighted_risk_score": 0.0, "overall_risk_score": 0.0, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "low", "primary_risk_driver": None, "data_confidence": 0.67, "confidence_level": "medium", "missing_dimensions": ["demand_uncertainty", "supplier_dependency"], "risk_factors": {"overstock": {"policy_overstock_score": 0, "demand_overstock_score": 0, "target_policy_status": "active_target"}, "supplier_dependency": {"supplier_concentration_score": None, "lead_time_variability_score": None, "incoming_order_dependency_score": None}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                ],
            },
            "metrics": {"record_count": 2, "critical_count": 1, "high_count": 0, "medium_count": 0, "low_count": 1, "insufficient_data_count": 0, "warehouses_assessed": 1, "high_pressure_warehouses": 0, "max_warehouse_utilization_pct": 20.0},
            "findings": [
                {"title": "Critical Product Inventory Risk Detected", "description": "1 product-warehouse pair(s) classified as critical product-level risk.", "evidence": ["P3a @ WH1: overall_risk_score=75.0 (weighted=59.5, critical_floor_applied=True, primary_driver=stockout_risk)"]},
            ],
            "risks": ["1 product-warehouse pair(s) are at critical product-level inventory risk."],
            "recommendations": [
                {"action": "Prioritize urgent replenishment review for critical stockout-risk SKUs.", "reason": "Critical stockout exposure risks immediate lost sales and fulfillment disruption.", "priority": "high"},
            ],
            "assumptions": list(cap6_assumptions),
            "errors": [],
        },
        expected_recommendation_classes=("CAP6_CRITICAL_STOCKOUT_REVIEW",),
        subcases=(
            _sc("SC_CAP06_CONF_EXACT_MIN_GATE_0_56", "BA_CAP06_LOW_CONFIDENCE_WITH_AND_WITHOUT_CRITICAL", "EXEC_17B", "inventory_risk_assessment", "option_b", "0.56 medium confidence with critical floor + 0.67 == minimum_confidence gate", ("P3a@WH1", "P3b@WH1")),
        ),
    )

    exec_18 = BusinessAccuracyExecution(
        execution_id="EXEC_18",
        parent_scenario_id="BA_CAP06_ZERO_TARGET_AND_SUPPLIER_COUNTS",
        capability="inventory_risk_assessment",
        expected_tool="inventory_risk_assessment_tool",
        contract_option="option_b",
        task_description="Assess discontinued vs active zero-target and supplier participation counts.",
        tool_args={"analysis_period_days": 30, "minimum_confidence": 0.5},
        repository_fixtures={
            "latest_snapshots": [
                {"product_id": "P1", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 30, "reserved_quantity": 0},
                {"product_id": "P2", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 30, "reserved_quantity": 0},
                {"product_id": "P3", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P4", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
            ],
            "replenishment_policies": [
                {"product_id": "P1", "warehouse_id": "WH1", "safety_stock": 0, "target_stock_level": 0},
                {"product_id": "P2", "warehouse_id": "WH1", "safety_stock": 0, "target_stock_level": 0},
            ],
            "product_active_flags": [
                {"product_id": "P1", "is_active": False},
                {"product_id": "P2", "is_active": True},
                {"product_id": "P3", "is_active": True},
                {"product_id": "P4", "is_active": True},
            ],
            "sales_history": [],
            "snapshot_coverage_counts": [],
            "open_incoming_shipments": [],
            "historical_po_supplier_stats": [
                # P3: 1 normal received PO + 1 partially received cancelled PO -> po_count=2, supplier_count=1, lead_time_po_count=1
                {"product_id": "P3", "warehouse_id": "WH1", "supplier_count": 1, "po_count": 2, "lead_time_po_count": 1, "avg_lead_time_days": 5.0, "lead_time_std": None},
                # P4: PO-3 (cancelled, received=0) & PO-4 (pending, received=0, expected_arrival_date=None) -> HAVING returns no row (po_stat=None)
            ],
            "warehouse_capacity_usage": [
                {"warehouse_id": "WH1", "warehouse_name": "WH1", "storage_capacity_m3": 1000.0, "stocked_sku_count": 4, "missing_volume_stocked_sku_count": 0, "used_volume_m3": 200.0},
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Inventory risk assessment completed successfully. Evaluated 4 records across 1 warehouses (0 critical, 0 high, 0 medium, 0 low, 4 insufficient_data).",
            "data": {
                "record_count": 4,
                "risk_assessment_period_days": 30,
                "warehouse_capacity_summary": [
                    {"warehouse_id": "WH1", "warehouse_name": "WH1", "used_volume_m3": 200.0, "storage_capacity_m3": 1000.0, "utilization_pct": 20.0, "warehouse_capacity_score": 0, "status": "low", "scope": "warehouse_level"},
                ],
                "risk_results": [
                    {"product_id": "P1", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 30, "stockout_risk_score": None, "overstock_risk_score": 80, "demand_uncertainty_score": None, "supplier_dependency_score": None, "warehouse_capacity_score": 0, "weighted_risk_score": 80.0, "overall_risk_score": None, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "insufficient_data", "primary_risk_driver": "overstock_risk", "data_confidence": 0.28, "confidence_level": "low", "missing_dimensions": ["stockout_risk", "demand_uncertainty", "supplier_dependency"], "risk_factors": {"overstock": {"policy_overstock_score": 80, "demand_overstock_score": None, "target_policy_status": "confirmed_discontinued_zero_target"}, "supplier_dependency": {"supplier_concentration_score": None, "lead_time_variability_score": None, "incoming_order_dependency_score": None}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P2", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 30, "stockout_risk_score": None, "overstock_risk_score": None, "demand_uncertainty_score": None, "supplier_dependency_score": None, "warehouse_capacity_score": 0, "weighted_risk_score": None, "overall_risk_score": None, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "insufficient_data", "primary_risk_driver": None, "data_confidence": 0.0, "confidence_level": "low", "missing_dimensions": ["stockout_risk", "overstock_risk", "demand_uncertainty", "supplier_dependency"], "risk_factors": {"overstock": {"policy_overstock_score": None, "demand_overstock_score": None, "target_policy_status": "unconfirmed_zero_target"}, "supplier_dependency": {"supplier_concentration_score": None, "lead_time_variability_score": None, "incoming_order_dependency_score": None}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P3", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 50, "stockout_risk_score": None, "overstock_risk_score": None, "demand_uncertainty_score": None, "supplier_dependency_score": 40, "warehouse_capacity_score": 0, "weighted_risk_score": 40.0, "overall_risk_score": None, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "insufficient_data", "primary_risk_driver": "supplier_dependency", "data_confidence": 0.17, "confidence_level": "low", "missing_dimensions": ["stockout_risk", "overstock_risk", "demand_uncertainty"], "risk_factors": {"overstock": {"policy_overstock_score": None, "demand_overstock_score": None, "target_policy_status": "missing_or_invalid"}, "supplier_dependency": {"supplier_concentration_score": 40, "lead_time_variability_score": None, "incoming_order_dependency_score": 0}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                    {"product_id": "P4", "warehouse_id": "WH1", "as_of_date": "2026-03-15", "available_quantity": 50, "stockout_risk_score": None, "overstock_risk_score": None, "demand_uncertainty_score": None, "supplier_dependency_score": None, "warehouse_capacity_score": 0, "weighted_risk_score": None, "overall_risk_score": None, "critical_dimension_detected": False, "critical_floor_applied": False, "status": "insufficient_data", "primary_risk_driver": None, "data_confidence": 0.0, "confidence_level": "low", "missing_dimensions": ["stockout_risk", "overstock_risk", "demand_uncertainty", "supplier_dependency"], "risk_factors": {"overstock": {"policy_overstock_score": None, "demand_overstock_score": None, "target_policy_status": "missing_or_invalid"}, "supplier_dependency": {"supplier_concentration_score": None, "lead_time_variability_score": None, "incoming_order_dependency_score": None}, "warehouse_capacity": {"scope": "warehouse_level", "utilization_pct": 20.0, "warehouse_capacity_score": 0, "combined_overstock_capacity_pressure": False}}},
                ],
            },
            "metrics": {"record_count": 4, "critical_count": 0, "high_count": 0, "medium_count": 0, "low_count": 0, "insufficient_data_count": 4, "warehouses_assessed": 1, "high_pressure_warehouses": 0, "max_warehouse_utilization_pct": 20.0},
            "findings": [
                {"title": "Incomplete Data for Subset of Products", "description": "4 product-warehouse pair(s) had insufficient product-level data confidence (< 0.5) and no critical breach.", "evidence": ["P1 @ WH1: missing=['stockout_risk', 'demand_uncertainty', 'supplier_dependency']", "P2 @ WH1: missing=['stockout_risk', 'overstock_risk', 'demand_uncertainty', 'supplier_dependency']", "P3 @ WH1: missing=['stockout_risk', 'overstock_risk', 'demand_uncertainty']", "P4 @ WH1: missing=['stockout_risk', 'overstock_risk', 'demand_uncertainty', 'supplier_dependency']"]},
            ],
            "risks": [],
            "recommendations": [
                {"action": "Verify missing sales history, policies, or PO records for products flagged with insufficient_data.", "reason": "Missing signals reduce assessment confidence and prevent full multi-dimensional risk scoring.", "priority": "medium"},
            ],
            "assumptions": list(cap6_assumptions),
            "errors": [],
        },
        expected_recommendation_classes=("CAP6_INCOMPLETE_DATA_REVIEW",),
        subcases=(
            _sc("SC_CAP06_DISCONTINUED_ZERO_TARGET_80", "BA_CAP06_ZERO_TARGET_AND_SUPPLIER_COUNTS", "EXEC_18", "inventory_risk_assessment", "option_b", "discontinued SKU with target==0 and stock>0 -> policy_overstock=80", ("P1@WH1",)),
            _sc("SC_CAP06_ACTIVE_UNCONFIRMED_ZERO_TARGET_NONE", "BA_CAP06_ZERO_TARGET_AND_SUPPLIER_COUNTS", "EXEC_18", "inventory_risk_assessment", "option_b", "active SKU with target==0 -> unconfirmed_zero_target, score=None", ("P2@WH1",)),
            _sc("SC_CAP06_SUPPLIER_PARTIALLY_RECEIVED_CANCELLED_COUNTS", "BA_CAP06_ZERO_TARGET_AND_SUPPLIER_COUNTS", "EXEC_18", "inventory_risk_assessment", "option_b", "partially received cancelled PO counts for supplier concentration (40) but excluded from lead-time variability (None)", ("P3@WH1",)),
            _sc("SC_CAP06_SUPPLIER_FULLY_CANCELLED_AND_UNRECEIVED_EXCLUDED", "BA_CAP06_ZERO_TARGET_AND_SUPPLIER_COUNTS", "EXEC_18", "inventory_risk_assessment", "option_b", "fully cancelled and unreceived POs with missing arrival excluded -> po_stat=None", ("P4@WH1",)),
        ),
    )

    # ---- EXEC_19 .. EXEC_21: Capability 7 (warehouse_capacity_analysis) ----
    wh_specs_19 = [
        ("WH_01", 10000.0, 1999, 0, "underutilized", 19.99, 8001.0, 0.0, 0, 0.0, 1999.0, 8001.0, 0.0, 19.99, "underutilized", False),
        ("WH_02", 10000.0, 2000, 0, "optimal", 20.0, 8000.0, 0.0, 0, 0.0, 2000.0, 8000.0, 0.0, 20.0, "optimal", False),
        ("WH_03", 10000.0, 7499, 0, "optimal", 74.99, 2501.0, 0.0, 0, 0.0, 7499.0, 2501.0, 0.0, 74.99, "optimal", False),
        ("WH_04", 10000.0, 7500, 0, "medium", 75.0, 2500.0, 0.0, 0, 0.0, 7500.0, 2500.0, 0.0, 75.0, "medium", False),
        ("WH_05", 10000.0, 8499, 0, "medium", 84.99, 1501.0, 0.0, 0, 0.0, 8499.0, 1501.0, 0.0, 84.99, "medium", False),
        ("WH_06", 10000.0, 8500, 0, "high", 85.0, 1500.0, 0.0, 0, 0.0, 8500.0, 1500.0, 0.0, 85.0, "high", False),
        ("WH_07", 10000.0, 9499, 0, "high", 94.99, 501.0, 0.0, 0, 0.0, 9499.0, 501.0, 0.0, 94.99, "high", False),
        ("WH_08", 10000.0, 9500, 0, "critical", 95.0, 500.0, 0.0, 0, 0.0, 9500.0, 500.0, 0.0, 95.0, "critical", False),
        ("WH_09", 10000.0, 10000, 0, "critical", 100.0, 0.0, 0.0, 0, 0.0, 10000.0, 0.0, 0.0, 100.0, "critical", False),
        ("WH_10", 10000.0, 10001, 0, "over_capacity", 100.01, 0.0, 1.0, 0, 0.0, 10001.0, 0.0, 1.0, 100.01, "over_capacity", False),
        ("WH_11", 2000.0, 1600, 600, "medium", 80.0, 400.0, 0.0, 200, 200.0, 1800.0, 200.0, 0.0, 90.0, "high", True),
        ("WH_12", 1000.0, 860, 0, "high", 86.0, 140.0, 0.0, 40, 40.0, 900.0, 100.0, 0.0, 90.0, "high", False),
    ]

    exec_19 = BusinessAccuracyExecution(
        execution_id="EXEC_19",
        parent_scenario_id="BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET",
        capability="warehouse_capacity_analysis",
        expected_tool="warehouse_capacity_analysis_tool",
        contract_option="option_b",
        task_description="Analyze warehouse capacity utilization tiers, breaches, and volume-weighted network metrics.",
        tool_args={},
        repository_fixtures={
            "warehouses": [
                {"warehouse_id": w[0], "warehouse_name": w[0], "region": "North", "storage_capacity_m3": w[1]}
                for w in wh_specs_19
            ],
            "latest_snapshots": [
                {"product_id": "P_UNIT", "warehouse_id": w[0], "snapshot_date": _D0, "on_hand_quantity": w[2], "reserved_quantity": w[3]}
                for w in wh_specs_19
            ],
            "products_catalog": [
                {"product_id": "P_UNIT", "product_name": "Unit SKU", "category": "General", "volume_m3": 1.0, "weight_kg": 1.0},
            ],
            "open_incoming_shipments": [
                {"product_id": "P_UNIT", "warehouse_id": "WH_11", "expected_arrival_date": date(2026, 3, 20), "status": "in_transit", "ordered_quantity": 200, "received_quantity": 0},
                {"product_id": "P_UNIT", "warehouse_id": "WH_12", "expected_arrival_date": date(2026, 3, 20), "status": "pending", "ordered_quantity": 40, "received_quantity": 0},
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Warehouse capacity analysis completed successfully. Analyzed 12 warehouses (1 over_capacity, 2 critical, 3 high, 3 medium, 2 optimal, 1 underutilized, 0 insufficient_data).",
            "data": {
                "record_count": 12,
                "as_of_date": "2026-03-15",
                "snapshot_dates_consistent": True,
                "warehouse_results": [
                    {
                        "warehouse_id": w[0],
                        "warehouse_name": w[0],
                        "region": "North",
                        "as_of_date": "2026-03-15",
                        "storage_capacity_m3": w[1],
                        "stocked_sku_count": 1,
                        "total_on_hand_units": w[2],
                        "total_reserved_units": w[3],
                        "used_volume_m3": float(w[2]),
                        "reserved_volume_m3": float(w[3]),
                        "available_capacity_m3": w[6],
                        "overflow_volume_m3": w[7],
                        "current_utilization_pct": w[5],
                        "status": w[4],
                        "incoming_units": w[8],
                        "incoming_volume_m3": w[9],
                        "projected_used_volume_m3": w[10],
                        "projected_available_capacity_m3": w[11],
                        "projected_overflow_volume_m3": w[12],
                        "projected_utilization_pct": w[13],
                        "projected_status": w[14],
                        "incoming_breach_risk": w[15],
                        "current_data_complete": True,
                        "incoming_volume_complete": True,
                        "projected_data_complete": True,
                        "insufficient_data_reason": None,
                        "top_space_consumers": [
                            {
                                "product_id": "P_UNIT",
                                "product_name": "Unit SKU",
                                "category": "General",
                                "on_hand_quantity": w[2],
                                "occupied_volume_m3": float(w[2]),
                                "share_of_used_volume_pct": 100.0,
                            }
                        ],
                        "category_volume_breakdown": {
                            "General": {
                                "occupied_volume_m3": float(w[2]),
                                "share_of_used_volume_pct": 100.0,
                            }
                        },
                    }
                    for w in wh_specs_19
                ],
            },
            "metrics": {"record_count": 12, "total_storage_capacity_m3": 103000.0, "total_used_volume_m3": 77457.0, "total_incoming_volume_m3": 240.0, "total_projected_used_volume_m3": 77697.0, "network_utilization_pct": 75.2, "network_projected_utilization_pct": 75.43, "over_capacity_warehouses": 1, "critical_warehouses": 2, "high_utilization_warehouses": 3, "medium_utilization_warehouses": 3, "optimal_warehouses": 2, "underutilized_warehouses": 1, "insufficient_data_warehouses": 0, "incoming_breach_warehouses": 1, "incomplete_capacity_warehouses": 0, "incomplete_current_warehouses": 0, "incomplete_incoming_warehouses": 0, "incomplete_projected_warehouses": 0},
            "findings": [
                {"title": "Constrained Warehouse Capacity Detected", "description": "6 warehouse(s) are currently at high, critical, or over-capacity utilization.", "evidence": ["WH_06: status=high, utilization=85.0%, used=8500.0/10000.0 m3", "WH_07: status=high, utilization=94.99%, used=9499.0/10000.0 m3", "WH_08: status=critical, utilization=95.0%, used=9500.0/10000.0 m3", "WH_09: status=critical, utilization=100.0%, used=10000.0/10000.0 m3", "WH_10: status=over_capacity, utilization=100.01%, used=10001.0/10000.0 m3", "WH_12: status=high, utilization=86.0%, used=860.0/1000.0 m3"]},
                {"title": "Incoming Shipments Projected to Breach Capacity Threshold", "description": "1 warehouse(s) are projected to cross into high, critical, or over-capacity utilization once open POs arrive.", "evidence": ["WH_11: current=80.0% (medium) -> projected=90.0% (high)"]},
                {"title": "Underutilized Warehouse Capacity Available", "description": "1 warehouse(s) currently have low physical space utilization.", "evidence": ["WH_01: utilization=19.99%, available_capacity=8001.0 m3"]},
            ],
            "risks": [
                "6 warehouse(s) face immediate physical storage capacity constraints.",
                "1 warehouse(s) are projected to breach capacity thresholds upon PO arrival.",
            ],
            "recommendations": [
                {"action": "Rebalance inventory or redirect incoming purchase orders away from constrained warehouses.", "reason": "High or over-capacity warehouses risk receiving delays and overflow storage costs.", "priority": "high"},
                {"action": "Review expected arrival schedules and warehouse assignments for open purchase orders.", "reason": "Pending and in-transit deliveries will push warehouse utilization into a higher constraint tier.", "priority": "high"},
            ],
            "assumptions": list(cap7_assumptions),
            "errors": [],
        },
        expected_recommendation_classes=(
            "CAP7_CONSTRAINED_WAREHOUSE_REBALANCE",
            "CAP7_INCOMING_BREACH_SCHEDULE_REVIEW",
        ),
        subcases=(
            _sc("SC_CAP07_UTIL_19_99", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "19.99% -> underutilized", ("WH_01",)),
            _sc("SC_CAP07_UTIL_20_00", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "20.00% -> optimal", ("WH_02",)),
            _sc("SC_CAP07_UTIL_74_99", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "74.99% -> optimal", ("WH_03",)),
            _sc("SC_CAP07_UTIL_75_00", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "75.00% -> medium", ("WH_04",)),
            _sc("SC_CAP07_UTIL_84_99", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "84.99% -> medium", ("WH_05",)),
            _sc("SC_CAP07_UTIL_85_00", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "85.00% -> high", ("WH_06",)),
            _sc("SC_CAP07_UTIL_94_99", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "94.99% -> high", ("WH_07",)),
            _sc("SC_CAP07_UTIL_95_00", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "95.00% -> critical", ("WH_08",)),
            _sc("SC_CAP07_UTIL_100_00", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "100.00% -> critical, overflow=0", ("WH_09",)),
            _sc("SC_CAP07_UTIL_100_01", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "100.01% -> over_capacity, overflow=1.0", ("WH_10",)),
            _sc("SC_CAP07_RESERVED_NOT_DOUBLE_COUNTED", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "reserved_volume_m3 informational only, not added again to used_volume_m3", ("WH_11",)),
            _sc("SC_CAP07_BREACH_TRUE_UPWARD_CROSS", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "medium -> high upward crossing sets incoming_breach_risk=True", ("WH_11",), check_recommendations=True),
            _sc("SC_CAP07_BREACH_FALSE_SAME_TIER", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "high -> high within same tier sets incoming_breach_risk=False", ("WH_12",)),
            _sc("SC_CAP07_VOLUME_WEIGHTED_NETWORK", "BA_CAP07_OCCUPANCY_TIERS_BREACH_AND_WEIGHTED_NET", "EXEC_19", "warehouse_capacity_analysis", "option_b", "network utilization is volume-weighted SUM(used)/SUM(cap)*100 = 75.2%", check_metrics=True),
        ),
    )

    exec_20 = BusinessAccuracyExecution(
        execution_id="EXEC_20",
        parent_scenario_id="BA_CAP07_EMPTY_WAREHOUSE_ZERO_SAFE",
        capability="warehouse_capacity_analysis",
        expected_tool="warehouse_capacity_analysis_tool",
        contract_option="option_b",
        task_description="Analyze empty warehouse capacity safely without division by zero.",
        tool_args={},
        repository_fixtures={
            "warehouses": [
                {"warehouse_id": "WH_EMPTY", "warehouse_name": "WH_EMPTY", "region": "North", "storage_capacity_m3": 500.0},
            ],
            "latest_snapshots": [],
            "products_catalog": [],
            "open_incoming_shipments": [],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Warehouse capacity analysis completed successfully. Analyzed 1 warehouses (0 over_capacity, 0 critical, 0 high, 0 medium, 0 optimal, 1 underutilized, 0 insufficient_data).",
            "data": {
                "record_count": 1,
                "as_of_date": None,
                "snapshot_dates_consistent": True,
                "warehouse_results": [
                    {"warehouse_id": "WH_EMPTY", "warehouse_name": "WH_EMPTY", "region": "North", "as_of_date": None, "storage_capacity_m3": 500.0, "stocked_sku_count": 0, "total_on_hand_units": 0, "total_reserved_units": 0, "used_volume_m3": 0.0, "reserved_volume_m3": 0.0, "available_capacity_m3": 500.0, "overflow_volume_m3": 0.0, "current_utilization_pct": 0.0, "status": "underutilized", "incoming_units": 0, "incoming_volume_m3": 0.0, "projected_used_volume_m3": 0.0, "projected_available_capacity_m3": 500.0, "projected_overflow_volume_m3": 0.0, "projected_utilization_pct": 0.0, "projected_status": "underutilized", "incoming_breach_risk": False, "current_data_complete": True, "incoming_volume_complete": True, "projected_data_complete": True, "insufficient_data_reason": None, "top_space_consumers": [], "category_volume_breakdown": {}},
                ],
            },
            "metrics": {"record_count": 1, "total_storage_capacity_m3": 500.0, "total_used_volume_m3": 0.0, "total_incoming_volume_m3": 0.0, "total_projected_used_volume_m3": 0.0, "network_utilization_pct": 0.0, "network_projected_utilization_pct": 0.0, "over_capacity_warehouses": 0, "critical_warehouses": 0, "high_utilization_warehouses": 0, "medium_utilization_warehouses": 0, "optimal_warehouses": 0, "underutilized_warehouses": 1, "insufficient_data_warehouses": 0, "incoming_breach_warehouses": 0, "incomplete_capacity_warehouses": 0, "incomplete_current_warehouses": 0, "incomplete_incoming_warehouses": 0, "incomplete_projected_warehouses": 0},
            "findings": [
                {"title": "Underutilized Warehouse Capacity Available", "description": "1 warehouse(s) currently have low physical space utilization.", "evidence": ["WH_EMPTY: utilization=0.0%, available_capacity=500.0 m3"]},
            ],
            "risks": [],
            "recommendations": [],
            "assumptions": list(cap7_assumptions),
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc("SC_CAP07_EMPTY_WH_ZERO_DIV_SAFE", "BA_CAP07_EMPTY_WAREHOUSE_ZERO_SAFE", "EXEC_20", "warehouse_capacity_analysis", "option_b", "empty warehouse handled safely with 0.0% utilization and empty consumers/categories", ("WH_EMPTY",), check_metrics=True),
        ),
    )

    exec_21 = BusinessAccuracyExecution(
        execution_id="EXEC_21",
        parent_scenario_id="BA_CAP07_INCOMPLETE_DATA_AND_STALE_DATES",
        capability="warehouse_capacity_analysis",
        expected_tool="warehouse_capacity_analysis_tool",
        contract_option="option_b",
        task_description="Analyze warehouse capacity with incomplete volumes, missing capacity, and mixed snapshot dates.",
        tool_args={},
        repository_fixtures={
            "warehouses": [
                {"warehouse_id": "WH1", "warehouse_name": "WH1", "region": "North", "storage_capacity_m3": 1000.0},
                {"warehouse_id": "WH2", "warehouse_name": "WH2", "region": "South", "storage_capacity_m3": None},
            ],
            "latest_snapshots": [
                {"product_id": "P_OK", "warehouse_id": "WH1", "snapshot_date": date(2026, 3, 15), "on_hand_quantity": 500, "reserved_quantity": 0},
                {"product_id": "P_OK", "warehouse_id": "WH2", "snapshot_date": date(2026, 3, 10), "on_hand_quantity": 100, "reserved_quantity": 0},
            ],
            "products_catalog": [
                {"product_id": "P_OK", "product_name": "OK SKU", "category": "General", "volume_m3": 1.0, "weight_kg": 1.0},
                {"product_id": "P_NOVOL", "product_name": "NoVol SKU", "category": "General", "volume_m3": None, "weight_kg": 1.0},
            ],
            "open_incoming_shipments": [
                {"product_id": "P_NOVOL", "warehouse_id": "WH1", "expected_arrival_date": date(2026, 3, 20), "status": "in_transit", "ordered_quantity": 50, "received_quantity": 0},
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Warehouse capacity analysis completed successfully. Analyzed 2 warehouses (0 over_capacity, 0 critical, 0 high, 0 medium, 1 optimal, 0 underutilized, 1 insufficient_data).",
            "data": {
                "record_count": 2,
                "as_of_date": "2026-03-15",
                "snapshot_dates_consistent": False,
                "warehouse_results": [
                    {"warehouse_id": "WH1", "warehouse_name": "WH1", "region": "North", "as_of_date": "2026-03-15", "storage_capacity_m3": 1000.0, "stocked_sku_count": 1, "total_on_hand_units": 500, "total_reserved_units": 0, "used_volume_m3": 500.0, "reserved_volume_m3": 0.0, "available_capacity_m3": 500.0, "overflow_volume_m3": 0.0, "current_utilization_pct": 50.0, "status": "optimal", "incoming_units": 50, "incoming_volume_m3": None, "projected_used_volume_m3": None, "projected_available_capacity_m3": None, "projected_overflow_volume_m3": None, "projected_utilization_pct": None, "projected_status": "insufficient_data", "incoming_breach_risk": None, "current_data_complete": True, "incoming_volume_complete": False, "projected_data_complete": False, "insufficient_data_reason": "missing_incoming_product_volume", "top_space_consumers": [{"product_id": "P_OK", "product_name": "OK SKU", "category": "General", "on_hand_quantity": 500, "occupied_volume_m3": 500.0, "share_of_used_volume_pct": 100.0}], "category_volume_breakdown": {"General": {"occupied_volume_m3": 500.0, "share_of_used_volume_pct": 100.0}}},
                    {"warehouse_id": "WH2", "warehouse_name": "WH2", "region": "South", "as_of_date": "2026-03-10", "storage_capacity_m3": None, "stocked_sku_count": 1, "total_on_hand_units": 100, "total_reserved_units": 0, "used_volume_m3": None, "reserved_volume_m3": None, "available_capacity_m3": None, "overflow_volume_m3": None, "current_utilization_pct": None, "status": "insufficient_data", "incoming_units": 0, "incoming_volume_m3": 0.0, "projected_used_volume_m3": None, "projected_available_capacity_m3": None, "projected_overflow_volume_m3": None, "projected_utilization_pct": None, "projected_status": "insufficient_data", "incoming_breach_risk": None, "current_data_complete": False, "incoming_volume_complete": True, "projected_data_complete": False, "insufficient_data_reason": "missing_or_invalid_capacity", "top_space_consumers": [], "category_volume_breakdown": {}},
                ],
            },
            "metrics": {"record_count": 2, "total_storage_capacity_m3": None, "total_used_volume_m3": None, "total_incoming_volume_m3": None, "total_projected_used_volume_m3": None, "network_utilization_pct": None, "network_projected_utilization_pct": None, "over_capacity_warehouses": 0, "critical_warehouses": 0, "high_utilization_warehouses": 0, "medium_utilization_warehouses": 0, "optimal_warehouses": 1, "underutilized_warehouses": 0, "insufficient_data_warehouses": 1, "incoming_breach_warehouses": 0, "incomplete_capacity_warehouses": 1, "incomplete_current_warehouses": 1, "incomplete_incoming_warehouses": 1, "incomplete_projected_warehouses": 2},
            "findings": [
                {"title": "Incomplete Capacity or Product Volume Data", "description": "2 warehouse(s) have incomplete current or incoming volume data.", "evidence": ["WH1: reason=missing_incoming_product_volume, current_complete=True, incoming_complete=False", "WH2: reason=missing_or_invalid_capacity, current_complete=False, incoming_complete=True"]},
            ],
            "risks": [],
            "recommendations": [
                {"action": "Populate missing warehouse storage capacities or product unit volumes.", "reason": "Incomplete volume or capacity metadata prevents complete warehouse and network utilization reporting.", "priority": "medium"},
            ],
            "assumptions": [
                *cap7_assumptions,
                "Latest snapshot dates differed across warehouses/SKUs (2026-03-10 to 2026-03-15); 2026-03-15 was used as the unified analysis_as_of_date for incoming shipment filtering while each warehouse preserves its own latest snapshot date.",
            ],
            "errors": [],
        },
        expected_recommendation_classes=("CAP7_POPULATE_VOLUME_CAPACITY",),
        subcases=(
            _sc("SC_CAP07_INCOMPLETE_INCOMING_VOL", "BA_CAP07_INCOMPLETE_DATA_AND_STALE_DATES", "EXEC_21", "warehouse_capacity_analysis", "option_b", "incomplete incoming volume preserves current metrics, sets projected & breach_risk=None", ("WH1",), check_recommendations=True),
            _sc("SC_CAP07_MISSING_WH_CAPACITY_WITHHOLDS_NET", "BA_CAP07_INCOMPLETE_DATA_AND_STALE_DATES", "EXEC_21", "warehouse_capacity_analysis", "option_b", "missing warehouse capacity withholds network totals (None)", ("WH2",), check_metrics=True),
            _sc("SC_CAP07_INCONSISTENT_SNAPSHOT_DATES_DISCLOSED", "BA_CAP07_INCOMPLETE_DATA_AND_STALE_DATES", "EXEC_21", "warehouse_capacity_analysis", "option_b", "mixed snapshot dates set snapshot_dates_consistent=False and disclose in assumptions", ("WH1", "WH2")),
        ),
    )

    # ---- EXEC_22 .. EXEC_24: Capability 8 (replenishment_requirement_analysis) ----
    exec_22 = BusinessAccuracyExecution(
        execution_id="EXEC_22",
        parent_scenario_id="BA_CAP08_FULL_REPLENISHMENT_AND_FEASIBILITY",
        capability="replenishment_requirement_analysis",
        expected_tool="replenishment_requirement_analysis_tool",
        contract_option="option_b",
        task_description="Calculate replenishment requirements and warehouse capacity feasibility.",
        tool_args={"analysis_period_days": 30},
        repository_fixtures={
            "warehouses": [
                {"warehouse_id": "WH1", "warehouse_name": "WH1", "region": "North", "storage_capacity_m3": 1000.0},
                {"warehouse_id": "WH2", "warehouse_name": "WH2", "region": "South", "storage_capacity_m3": 100.0},
            ],
            "products_catalog": [
                {"product_id": "P1", "product_name": "P1", "category": "General", "volume_m3": 2.0, "weight_kg": 1.0, "is_active": True},
                {"product_id": "P2", "product_name": "P2", "category": "General", "volume_m3": 0.1, "weight_kg": 1.0, "is_active": True},
                {"product_id": "P3", "product_name": "P3", "category": "General", "volume_m3": 0.1, "weight_kg": 1.0, "is_active": True},
                {"product_id": "P4", "product_name": "P4", "category": "General", "volume_m3": 0.1, "weight_kg": 1.0, "is_active": True},
                {"product_id": "P5", "product_name": "P5", "category": "General", "volume_m3": 0.1, "weight_kg": 1.0, "is_active": True},
                {"product_id": "P6", "product_name": "P6", "category": "General", "volume_m3": 0.1, "weight_kg": 1.0, "is_active": True},
                {"product_id": "P7", "product_name": "P7", "category": "General", "volume_m3": 0.1, "weight_kg": 1.0, "is_active": False},
            ],
            "latest_snapshots": [
                {"product_id": "P1", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 10, "reserved_quantity": 0},
                {"product_id": "P1", "warehouse_id": "WH2", "snapshot_date": _D0, "on_hand_quantity": 10, "reserved_quantity": 0},
                {"product_id": "P2", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 10, "reserved_quantity": 0},
                {"product_id": "P2", "warehouse_id": "WH2", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P3", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 30, "reserved_quantity": 0},
                {"product_id": "P3", "warehouse_id": "WH2", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P4", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 48, "reserved_quantity": 0},
                {"product_id": "P4", "warehouse_id": "WH2", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P5", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 25, "reserved_quantity": 0},
                {"product_id": "P5", "warehouse_id": "WH2", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P6", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 80, "reserved_quantity": 0},
                {"product_id": "P6", "warehouse_id": "WH2", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P7", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 5, "reserved_quantity": 0},
                {"product_id": "P7", "warehouse_id": "WH2", "snapshot_date": _D0, "on_hand_quantity": 0, "reserved_quantity": 0},
            ],
            "replenishment_policies": [
                {"product_id": "P1", "warehouse_id": "WH1", "safety_stock": 15, "reorder_level": 35, "target_stock_level": 100},
                {"product_id": "P1", "warehouse_id": "WH2", "safety_stock": 15, "reorder_level": 35, "target_stock_level": 60},
                {"product_id": "P2", "warehouse_id": "WH1", "safety_stock": 15, "reorder_level": 35, "target_stock_level": 100},
                {"product_id": "P2", "warehouse_id": "WH2", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100},
                {"product_id": "P3", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100},
                {"product_id": "P3", "warehouse_id": "WH2", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100},
                {"product_id": "P4", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 250},
                {"product_id": "P4", "warehouse_id": "WH2", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100},
                {"product_id": "P5", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100},
                {"product_id": "P5", "warehouse_id": "WH2", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100},
                {"product_id": "P6", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100},
                {"product_id": "P6", "warehouse_id": "WH2", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100},
            ],
            "sales_history": [
                _single_day_sale("P1", "WH1", _D0, 60.0),
                _single_day_sale("P1", "WH2", _D0, 60.0),
                _single_day_sale("P2", "WH1", _D0, 60.0),
                _single_day_sale("P2", "WH2", _D0, 60.0),
                _single_day_sale("P3", "WH1", _D0, 60.0),
                _single_day_sale("P3", "WH2", _D0, 60.0),
                _single_day_sale("P4", "WH1", _D0, 90.0),
                _single_day_sale("P4", "WH2", _D0, 60.0),
                _single_day_sale("P5", "WH1", _D0, 60.0),
                _single_day_sale("P5", "WH2", _D0, 60.0),
                _single_day_sale("P6", "WH1", _D0, 60.0),
                _single_day_sale("P6", "WH2", _D0, 60.0),
            ],
            "open_incoming_shipments": [
                {"product_id": "P1", "warehouse_id": "WH1", "expected_arrival_date": date(2026, 3, 20), "status": "in_transit", "ordered_quantity": 20, "received_quantity": 0},
                {"product_id": "P2", "warehouse_id": "WH1", "expected_arrival_date": date(2026, 3, 20), "status": "in_transit", "ordered_quantity": 95, "received_quantity": 0},
                {"product_id": "P5", "warehouse_id": "WH1", "expected_arrival_date": date(2026, 3, 20), "status": "pending", "ordered_quantity": 30, "received_quantity": 0},
            ],
            "historical_lead_times": [
                {"product_id": f"P{i}", "warehouse_id": wh, "avg_lead_time_days": 10.0, "po_count": 2}
                for i in range(1, 7)
                for wh in ("WH1", "WH2")
            ],
            "latest_unit_costs": [
                {"product_id": f"P{i}", "warehouse_id": wh, "unit_cost": 10.0}
                for i in range(1, 7)
                for wh in ("WH1", "WH2")
            ],
            "product_latest_unit_costs": [
                {"product_id": f"P{i}", "unit_cost": 10.0} for i in range(1, 7)
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Replenishment requirement analysis completed successfully. Evaluated 14 product-warehouse pairs (4 requiring replenishment: 2 urgent, 1 standard, 1 preventive; 1 expedite, 1 covered_by_incoming, 6 no_replenishment_needed, 2 discontinued, 0 insufficient_data).",
            "data": {
                "record_count": 14,
                "as_of_date": "2026-03-15",
                "analysis_period_days": 30,
                "snapshot_dates_consistent": True,
                "warehouse_replenishment_summary": [
                    {"warehouse_id": "WH1", "warehouse_name": "WH1", "items_requiring_replenishment": 3, "total_recommended_units": 342, "total_estimated_cost": 3420.0, "total_required_volume_m3": 167.2, "projected_available_capacity_m3": 907.7, "warehouse_projected_data_complete": True, "capacity_feasible": True, "incomplete_quantity_items": 0, "incomplete_cost_items": 0, "incomplete_volume_items": 0},
                    {"warehouse_id": "WH2", "warehouse_name": "WH2", "items_requiring_replenishment": 1, "total_recommended_units": 50, "total_estimated_cost": 500.0, "total_required_volume_m3": 100.0, "projected_available_capacity_m3": 55.0, "warehouse_projected_data_complete": True, "capacity_feasible": False, "incomplete_quantity_items": 0, "incomplete_cost_items": 0, "incomplete_volume_items": 0},
                ],
                "replenishment_results": [
                    {"product_id": "P1", "product_name": "P1", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 10, "reserved_quantity": 0, "available_quantity": 10, "incoming_quantity": 20, "inventory_position": 30, "safety_stock": 15, "configured_reorder_level": 35, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 35.0, "preventive_reorder_threshold": None, "effective_reorder_point": 35.0, "replenishment_required": True, "recommended_replenishment_quantity": 70, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 700.0, "required_volume_m3": 140.0, "urgent_low_stock_alert": True, "status": "urgent_replenishment", "insufficient_data_reason": None},
                    {"product_id": "P1", "product_name": "P1", "category": "General", "warehouse_id": "WH2", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 10, "reserved_quantity": 0, "available_quantity": 10, "incoming_quantity": 0, "inventory_position": 10, "safety_stock": 15, "configured_reorder_level": 35, "target_stock_level": 60, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 35.0, "preventive_reorder_threshold": None, "effective_reorder_point": 35.0, "replenishment_required": True, "recommended_replenishment_quantity": 50, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 500.0, "required_volume_m3": 100.0, "urgent_low_stock_alert": True, "status": "urgent_replenishment", "insufficient_data_reason": None},
                    {"product_id": "P2", "product_name": "P2", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 10, "reserved_quantity": 0, "available_quantity": 10, "incoming_quantity": 95, "inventory_position": 105, "safety_stock": 15, "configured_reorder_level": 35, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 35.0, "preventive_reorder_threshold": None, "effective_reorder_point": 35.0, "replenishment_required": False, "recommended_replenishment_quantity": 0, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 0.0, "required_volume_m3": 0.0, "urgent_low_stock_alert": True, "status": "expedite_incoming_order", "insufficient_data_reason": None},
                    {"product_id": "P2", "product_name": "P2", "category": "General", "warehouse_id": "WH2", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": False, "recommended_replenishment_quantity": 0, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 0.0, "required_volume_m3": 0.0, "urgent_low_stock_alert": False, "status": "no_replenishment_needed", "insufficient_data_reason": None},
                    {"product_id": "P3", "product_name": "P3", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 30, "reserved_quantity": 0, "available_quantity": 30, "incoming_quantity": 0, "inventory_position": 30, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": True, "recommended_replenishment_quantity": 70, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 700.0, "required_volume_m3": 7.0, "urgent_low_stock_alert": False, "status": "replenishment_required", "insufficient_data_reason": None},
                    {"product_id": "P3", "product_name": "P3", "category": "General", "warehouse_id": "WH2", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": False, "recommended_replenishment_quantity": 0, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 0.0, "required_volume_m3": 0.0, "urgent_low_stock_alert": False, "status": "no_replenishment_needed", "insufficient_data_reason": None},
                    {"product_id": "P4", "product_name": "P4", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 48, "reserved_quantity": 0, "available_quantity": 48, "incoming_quantity": 0, "inventory_position": 48, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 250, "average_daily_demand": 3.0, "demand_classification": "fast_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 40.0, "preventive_reorder_threshold": 50.0, "effective_reorder_point": 50.0, "replenishment_required": True, "recommended_replenishment_quantity": 202, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 2020.0, "required_volume_m3": 20.2, "urgent_low_stock_alert": False, "status": "preventive_replenishment", "insufficient_data_reason": None},
                    {"product_id": "P4", "product_name": "P4", "category": "General", "warehouse_id": "WH2", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": False, "recommended_replenishment_quantity": 0, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 0.0, "required_volume_m3": 0.0, "urgent_low_stock_alert": False, "status": "no_replenishment_needed", "insufficient_data_reason": None},
                    {"product_id": "P5", "product_name": "P5", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 25, "reserved_quantity": 0, "available_quantity": 25, "incoming_quantity": 30, "inventory_position": 55, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": False, "recommended_replenishment_quantity": 0, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 0.0, "required_volume_m3": 0.0, "urgent_low_stock_alert": False, "status": "covered_by_incoming_orders", "insufficient_data_reason": None},
                    {"product_id": "P5", "product_name": "P5", "category": "General", "warehouse_id": "WH2", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": False, "recommended_replenishment_quantity": 0, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 0.0, "required_volume_m3": 0.0, "urgent_low_stock_alert": False, "status": "no_replenishment_needed", "insufficient_data_reason": None},
                    {"product_id": "P6", "product_name": "P6", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 80, "reserved_quantity": 0, "available_quantity": 80, "incoming_quantity": 0, "inventory_position": 80, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": False, "recommended_replenishment_quantity": 0, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 0.0, "required_volume_m3": 0.0, "urgent_low_stock_alert": False, "status": "no_replenishment_needed", "insufficient_data_reason": None},
                    {"product_id": "P6", "product_name": "P6", "category": "General", "warehouse_id": "WH2", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": False, "recommended_replenishment_quantity": 0, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 0.0, "required_volume_m3": 0.0, "urgent_low_stock_alert": False, "status": "no_replenishment_needed", "insufficient_data_reason": None},
                    {"product_id": "P7", "product_name": "P7", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 5, "reserved_quantity": 0, "available_quantity": 5, "incoming_quantity": 0, "inventory_position": 5, "safety_stock": None, "configured_reorder_level": None, "target_stock_level": None, "average_daily_demand": None, "demand_classification": "insufficient_data", "lead_time_days": None, "lead_time_source": None, "calculated_reorder_point": None, "preventive_reorder_threshold": None, "effective_reorder_point": None, "replenishment_required": False, "recommended_replenishment_quantity": 0, "quantity_complete": True, "unit_cost": None, "unit_cost_source": None, "estimated_replenishment_cost": 0.0, "required_volume_m3": 0.0, "urgent_low_stock_alert": False, "status": "not_applicable_discontinued", "insufficient_data_reason": None},
                    {"product_id": "P7", "product_name": "P7", "category": "General", "warehouse_id": "WH2", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 0, "reserved_quantity": 0, "available_quantity": 0, "incoming_quantity": 0, "inventory_position": 0, "safety_stock": None, "configured_reorder_level": None, "target_stock_level": None, "average_daily_demand": None, "demand_classification": "insufficient_data", "lead_time_days": None, "lead_time_source": None, "calculated_reorder_point": None, "preventive_reorder_threshold": None, "effective_reorder_point": None, "replenishment_required": False, "recommended_replenishment_quantity": 0, "quantity_complete": True, "unit_cost": None, "unit_cost_source": None, "estimated_replenishment_cost": 0.0, "required_volume_m3": 0.0, "urgent_low_stock_alert": False, "status": "not_applicable_discontinued", "insufficient_data_reason": None},
                ],
            },
            "metrics": {"record_count": 14, "items_requiring_replenishment": 4, "urgent_count": 2, "expedite_count": 1, "replenishment_required_count": 1, "preventive_count": 1, "covered_by_incoming_count": 1, "no_replenishment_needed_count": 6, "discontinued_count": 2, "insufficient_data_count": 0, "total_recommended_units": 392, "total_estimated_cost": 3920.0, "total_required_volume_m3": 267.2, "capacity_infeasible_warehouses": 1, "capacity_unknown_warehouses": 0, "incomplete_quantity_items": 0, "incomplete_cost_items": 0, "incomplete_volume_items": 0, "stale_snapshot_items": 0},
            "findings": [
                {"title": "Urgent Replenishment Requirements Identified", "description": "2 product-warehouse pair(s) require urgent replenishment below safety stock.", "evidence": ["P1 @ WH1: recommended_qty=70, inventory_position=30, target=100", "P1 @ WH2: recommended_qty=50, inventory_position=10, target=60"]},
                {"title": "Incoming Purchase Orders Require Expediting", "description": "1 product-warehouse pair(s) are below safety stock but already covered to target by open incoming orders.", "evidence": ["P2 @ WH1: available=10, incoming=95, target=100"]},
                {"title": "Replenishment Exceeds Projected Warehouse Capacity", "description": "1 warehouse(s) lack sufficient projected storage space for total recommended replenishment volume.", "evidence": ["WH2: required=100.0 m3 > available=55.0 m3"]},
            ],
            "risks": [
                "2 SKU-warehouse pair(s) face immediate stockout risk without urgent replenishment.",
                "Recommended replenishment volume exceeds projected available space in 1 warehouse(s).",
            ],
            "recommendations": [
                {"action": "Forward urgent replenishment requirements to purchasing optimization and approval workflow.", "reason": "Physical stock is at or below safety stock and open POs do not reach target stock.", "priority": "high"},
                {"action": "Expedite existing open purchase orders instead of creating duplicate replenishment orders.", "reason": "Inventory position already meets target stock once incoming shipments arrive.", "priority": "high"},
                {"action": "Route capacity-constrained replenishment requirements through the Optimization component for staggered delivery or warehouse reallocation.", "reason": "Executing full replenishment simultaneously would exceed physical warehouse storage capacity.", "priority": "high"},
            ],
            "assumptions": list(cap8_assumptions),
            "errors": [],
        },
        expected_recommendation_classes=(
            "CAP8_FORWARD_URGENT_REPLENISHMENT",
            "CAP8_EXPEDITE_OPEN_PO",
            "CAP8_OPTIMIZE_CAPACITY_CONSTRAINED",
        ),
        subcases=(
            _sc("SC_CAP08_URGENT_REPLENISH", "BA_CAP08_FULL_REPLENISHMENT_AND_FEASIBILITY", "EXEC_22", "replenishment_requirement_analysis", "option_b", "available<=safety_stock and position<target -> urgent_replenishment using position", ("P1@WH1", "P1@WH2"), check_recommendations=True),
            _sc("SC_CAP08_EXPEDITE_QTY_ZERO", "BA_CAP08_FULL_REPLENISHMENT_AND_FEASIBILITY", "EXEC_22", "replenishment_requirement_analysis", "option_b", "available<=safety_stock and position>=target -> expedite_incoming_order qty=0", ("P2@WH1",), check_recommendations=True),
            _sc("SC_CAP08_STANDARD_REPLENISH", "BA_CAP08_FULL_REPLENISHMENT_AND_FEASIBILITY", "EXEC_22", "replenishment_requirement_analysis", "option_b", "position<=calculated_rop -> replenishment_required", ("P3@WH1",)),
            _sc("SC_CAP08_PREVENTIVE_REPLENISH", "BA_CAP08_FULL_REPLENISHMENT_AND_FEASIBILITY", "EXEC_22", "replenishment_requirement_analysis", "option_b", "fast-moving below preventive threshold -> preventive_replenishment", ("P4@WH1",)),
            _sc("SC_CAP08_COVERED_BY_INCOMING", "BA_CAP08_FULL_REPLENISHMENT_AND_FEASIBILITY", "EXEC_22", "replenishment_requirement_analysis", "option_b", "available<=ROP but position>ROP -> covered_by_incoming_orders qty=0", ("P5@WH1",)),
            _sc("SC_CAP08_NO_REPLENISH_NEEDED", "BA_CAP08_FULL_REPLENISHMENT_AND_FEASIBILITY", "EXEC_22", "replenishment_requirement_analysis", "option_b", "stock above ROP -> no_replenishment_needed qty=0", ("P6@WH1", "P2@WH2", "P3@WH2", "P4@WH2", "P5@WH2", "P6@WH2")),
            _sc("SC_CAP08_DISCONTINUED", "BA_CAP08_FULL_REPLENISHMENT_AND_FEASIBILITY", "EXEC_22", "replenishment_requirement_analysis", "option_b", "discontinued SKU -> not_applicable_discontinued", ("P7@WH1", "P7@WH2")),
            _sc("SC_CAP08_CAPACITY_FEASIBLE_TRUE_AND_FALSE", "BA_CAP08_FULL_REPLENISHMENT_AND_FEASIBILITY", "EXEC_22", "replenishment_requirement_analysis", "option_b", "WH1 feasible=True (167.2<=907.7) vs WH2 feasible=False (100.0>55.0)", summary_record_keys=("WH1", "WH2"), check_metrics=True, check_recommendations=True),
        ),
    )

    exec_23 = BusinessAccuracyExecution(
        execution_id="EXEC_23",
        parent_scenario_id="BA_CAP08_INCOMPLETE_URGENT_AND_INVALID_POLICY",
        capability="replenishment_requirement_analysis",
        expected_tool="replenishment_requirement_analysis_tool",
        contract_option="option_b",
        task_description="Analyze replenishment incomplete records, invalid policy, and urgent low-stock alert.",
        tool_args={"analysis_period_days": 30},
        repository_fixtures={
            "warehouses": [
                {"warehouse_id": "WH1", "warehouse_name": "WH1", "region": "North", "storage_capacity_m3": None},
            ],
            "products_catalog": [
                {"product_id": "P1", "product_name": "P1", "category": "General", "volume_m3": 1.0, "weight_kg": 1.0, "is_active": True},
                {"product_id": "P2", "product_name": "P2", "category": "General", "volume_m3": 1.0, "weight_kg": 1.0, "is_active": True},
                {"product_id": "P3", "product_name": "P3", "category": "General", "volume_m3": 1.0, "weight_kg": 1.0, "is_active": True},
                {"product_id": "P4", "product_name": "P4", "category": "General", "volume_m3": 1.0, "weight_kg": 1.0, "is_active": True},
            ],
            "latest_snapshots": [
                {"product_id": "P1", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 20, "reserved_quantity": 0},
                {"product_id": "P1", "warehouse_id": "WH_UNKNOWN", "snapshot_date": _D0, "on_hand_quantity": 10, "reserved_quantity": 0},
                # P2@WH1 missing snapshot
                {"product_id": "P3", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 50, "reserved_quantity": 0},
                {"product_id": "P4", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 5, "reserved_quantity": 0},
                {"product_id": "P_UNKNOWN", "warehouse_id": "WH1", "snapshot_date": _D0, "on_hand_quantity": 10, "reserved_quantity": 0},
            ],
            "replenishment_policies": [
                {"product_id": "P1", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 30},
                {"product_id": "P4", "warehouse_id": "WH1", "safety_stock": 15, "reorder_level": 30, "target_stock_level": 100},
            ],
            "sales_history": [
                _single_day_sale("P1", "WH1", _D0, 60.0),
            ],
            "open_incoming_shipments": [],
            "historical_lead_times": [
                {"product_id": "P1", "warehouse_id": "WH1", "avg_lead_time_days": 10.0, "po_count": 2},
                {"product_id": "P4", "warehouse_id": "WH1", "avg_lead_time_days": 10.0, "po_count": 2},
            ],
            "latest_unit_costs": [],
            "product_latest_unit_costs": [],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Replenishment requirement analysis completed successfully. Evaluated 6 product-warehouse pairs (0 requiring replenishment: 0 urgent, 0 standard, 0 preventive; 0 expedite, 0 covered_by_incoming, 0 no_replenishment_needed, 0 discontinued, 6 insufficient_data).",
            "data": {
                "record_count": 6,
                "as_of_date": "2026-03-15",
                "analysis_period_days": 30,
                "snapshot_dates_consistent": True,
                "warehouse_replenishment_summary": [
                    {"warehouse_id": "WH1", "warehouse_name": "WH1", "items_requiring_replenishment": 0, "total_recommended_units": None, "total_estimated_cost": None, "total_required_volume_m3": None, "projected_available_capacity_m3": None, "warehouse_projected_data_complete": False, "capacity_feasible": None, "incomplete_quantity_items": 5, "incomplete_cost_items": 0, "incomplete_volume_items": 0},
                ],
                "replenishment_results": [
                    {"product_id": "P1", "product_name": "P1", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 20, "reserved_quantity": 0, "available_quantity": 20, "incoming_quantity": 0, "inventory_position": 20, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 30, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": None, "recommended_replenishment_quantity": None, "quantity_complete": False, "unit_cost": None, "unit_cost_source": None, "estimated_replenishment_cost": None, "required_volume_m3": None, "urgent_low_stock_alert": False, "status": "insufficient_data", "insufficient_data_reason": "invalid_policy"},
                    {"product_id": "P1", "product_name": "P1", "category": "General", "warehouse_id": "WH_UNKNOWN", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 10, "reserved_quantity": 0, "available_quantity": 10, "incoming_quantity": 0, "inventory_position": 10, "safety_stock": None, "configured_reorder_level": None, "target_stock_level": None, "average_daily_demand": None, "demand_classification": "insufficient_data", "lead_time_days": 10.0, "lead_time_source": "product_historical_po", "calculated_reorder_point": None, "preventive_reorder_threshold": None, "effective_reorder_point": None, "replenishment_required": None, "recommended_replenishment_quantity": None, "quantity_complete": False, "unit_cost": None, "unit_cost_source": None, "estimated_replenishment_cost": None, "required_volume_m3": None, "urgent_low_stock_alert": False, "status": "insufficient_data", "insufficient_data_reason": "missing_warehouse_metadata"},
                    {"product_id": "P2", "product_name": "P2", "category": "General", "warehouse_id": "WH1", "snapshot_date": None, "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": None, "snapshot_age_days": None, "on_hand_quantity": None, "reserved_quantity": None, "available_quantity": None, "incoming_quantity": 0, "inventory_position": None, "safety_stock": None, "configured_reorder_level": None, "target_stock_level": None, "average_daily_demand": None, "demand_classification": "insufficient_data", "lead_time_days": None, "lead_time_source": None, "calculated_reorder_point": None, "preventive_reorder_threshold": None, "effective_reorder_point": None, "replenishment_required": None, "recommended_replenishment_quantity": None, "quantity_complete": False, "unit_cost": None, "unit_cost_source": None, "estimated_replenishment_cost": None, "required_volume_m3": None, "urgent_low_stock_alert": False, "status": "insufficient_data", "insufficient_data_reason": "missing_snapshot"},
                    {"product_id": "P3", "product_name": "P3", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": None, "configured_reorder_level": None, "target_stock_level": None, "average_daily_demand": None, "demand_classification": "insufficient_data", "lead_time_days": None, "lead_time_source": None, "calculated_reorder_point": None, "preventive_reorder_threshold": None, "effective_reorder_point": None, "replenishment_required": None, "recommended_replenishment_quantity": None, "quantity_complete": False, "unit_cost": None, "unit_cost_source": None, "estimated_replenishment_cost": None, "required_volume_m3": None, "urgent_low_stock_alert": False, "status": "insufficient_data", "insufficient_data_reason": "missing_policy"},
                    {"product_id": "P4", "product_name": "P4", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 5, "reserved_quantity": 0, "available_quantity": 5, "incoming_quantity": 0, "inventory_position": 5, "safety_stock": 15, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": None, "demand_classification": "insufficient_data", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": None, "preventive_reorder_threshold": None, "effective_reorder_point": None, "replenishment_required": None, "recommended_replenishment_quantity": None, "quantity_complete": False, "unit_cost": None, "unit_cost_source": None, "estimated_replenishment_cost": None, "required_volume_m3": None, "urgent_low_stock_alert": True, "status": "insufficient_data", "insufficient_data_reason": "missing_sales_data"},
                    {"product_id": "P_UNKNOWN", "product_name": None, "category": None, "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 10, "reserved_quantity": 0, "available_quantity": 10, "incoming_quantity": 0, "inventory_position": 10, "safety_stock": None, "configured_reorder_level": None, "target_stock_level": None, "average_daily_demand": None, "demand_classification": "insufficient_data", "lead_time_days": None, "lead_time_source": None, "calculated_reorder_point": None, "preventive_reorder_threshold": None, "effective_reorder_point": None, "replenishment_required": None, "recommended_replenishment_quantity": None, "quantity_complete": False, "unit_cost": None, "unit_cost_source": None, "estimated_replenishment_cost": None, "required_volume_m3": None, "urgent_low_stock_alert": False, "status": "insufficient_data", "insufficient_data_reason": "missing_product_metadata"},
                ],
            },
            "metrics": {"record_count": 6, "items_requiring_replenishment": 0, "urgent_count": 0, "expedite_count": 0, "replenishment_required_count": 0, "preventive_count": 0, "covered_by_incoming_count": 0, "no_replenishment_needed_count": 0, "discontinued_count": 0, "insufficient_data_count": 6, "total_recommended_units": None, "total_estimated_cost": None, "total_required_volume_m3": None, "capacity_infeasible_warehouses": 0, "capacity_unknown_warehouses": 1, "incomplete_quantity_items": 6, "incomplete_cost_items": 0, "incomplete_volume_items": 0, "stale_snapshot_items": 0},
            "findings": [
                {"title": "Urgent Low Stock With Incomplete Demand or Policy Data", "description": "1 product-warehouse pair(s) are at or below safety stock, but replenishment quantity could not be calculated due to incomplete data.", "evidence": ["P4 @ WH1: available=5, safety_stock=15, reason=missing_sales_data"]},
                {"title": "Incomplete Replenishment Requirement Data", "description": "6 product-warehouse pair(s) could not be fully evaluated for replenishment quantity.", "evidence": ["P1 @ WH1: reason=invalid_policy", "P1 @ WH_UNKNOWN: reason=missing_warehouse_metadata", "P2 @ WH1: reason=missing_snapshot", "P3 @ WH1: reason=missing_policy", "P4 @ WH1: reason=missing_sales_data"]},
            ],
            "risks": [
                "1 SKU-warehouse pair(s) are physically at or below safety stock without sufficient data to compute an automated replenishment quantity.",
            ],
            "recommendations": [
                {"action": "Immediately perform manual replenishment review for below-safety-stock items missing demand, lead-time, or target-stock data.", "reason": "Physical stock has breached safety stock even though automated quantity calculation was blocked.", "priority": "high"},
            ],
            "assumptions": list(cap8_assumptions),
            "errors": [],
        },
        expected_recommendation_classes=("CAP8_MANUAL_URGENT_LOW_STOCK",),
        subcases=(
            _sc("SC_CAP08_INVALID_TARGET_LE_ROP", "BA_CAP08_INCOMPLETE_URGENT_AND_INVALID_POLICY", "EXEC_23", "replenishment_requirement_analysis", "option_b", "target <= effective_rop -> invalid_policy with replenishment_required=None", ("P1@WH1",)),
            _sc("SC_CAP08_MISSING_SNAPSHOT", "BA_CAP08_INCOMPLETE_URGENT_AND_INVALID_POLICY", "EXEC_23", "replenishment_requirement_analysis", "option_b", "expected product-warehouse pair missing snapshot -> missing_snapshot", ("P2@WH1",)),
            _sc("SC_CAP08_MISSING_POLICY", "BA_CAP08_INCOMPLETE_URGENT_AND_INVALID_POLICY", "EXEC_23", "replenishment_requirement_analysis", "option_b", "missing replenishment policy -> missing_policy", ("P3@WH1",)),
            _sc("SC_CAP08_MISSING_PRODUCT_META", "BA_CAP08_INCOMPLETE_URGENT_AND_INVALID_POLICY", "EXEC_23", "replenishment_requirement_analysis", "option_b", "unknown product in snapshot -> missing_product_metadata", ("P_UNKNOWN@WH1",)),
            _sc("SC_CAP08_MISSING_WH_META", "BA_CAP08_INCOMPLETE_URGENT_AND_INVALID_POLICY", "EXEC_23", "replenishment_requirement_analysis", "option_b", "unknown warehouse in snapshot -> missing_warehouse_metadata", ("P1@WH_UNKNOWN",)),
            _sc("SC_CAP08_URGENT_LOW_STOCK_MISSING_DEMAND_ALERT", "BA_CAP08_INCOMPLETE_URGENT_AND_INVALID_POLICY", "EXEC_23", "replenishment_requirement_analysis", "option_b", "available<=safety_stock with missing sales preserves urgent_low_stock_alert=True and emits manual review recommendation", ("P4@WH1",), check_recommendations=True, check_findings=True),
            _sc("SC_CAP08_WITHHELD_TOTALS_AND_UNKNOWN_FEASIBILITY", "BA_CAP08_INCOMPLETE_URGENT_AND_INVALID_POLICY", "EXEC_23", "replenishment_requirement_analysis", "option_b", "incomplete quantity/capacity withholds warehouse & network totals and capacity_feasible=None", summary_record_keys=("WH1",), check_metrics=True),
        ),
    )

    exec_24 = BusinessAccuracyExecution(
        execution_id="EXEC_24",
        parent_scenario_id="BA_CAP08_STALE_SNAPSHOT_AND_COST_FALLBACK",
        capability="replenishment_requirement_analysis",
        expected_tool="replenishment_requirement_analysis_tool",
        contract_option="option_b",
        task_description="Analyze replenishment stale snapshot disclosure, unit-cost fallback, and fractional ceil rounding.",
        tool_args={"analysis_period_days": 30},
        repository_fixtures={
            "warehouses": [
                {"warehouse_id": "WH1", "warehouse_name": "WH1", "region": "North", "storage_capacity_m3": 1000.0},
            ],
            "products_catalog": [
                {"product_id": f"P{i}", "product_name": f"P{i}", "category": "General", "volume_m3": 1.0, "weight_kg": 1.0, "is_active": True}
                for i in range(1, 6)
            ],
            "latest_snapshots": [
                {"product_id": "P1", "warehouse_id": "WH1", "snapshot_date": date(2026, 3, 10), "on_hand_quantity": 20, "reserved_quantity": 0},
                {"product_id": "P2", "warehouse_id": "WH1", "snapshot_date": date(2026, 3, 15), "on_hand_quantity": 20, "reserved_quantity": 0},
                {"product_id": "P3", "warehouse_id": "WH1", "snapshot_date": date(2026, 3, 15), "on_hand_quantity": 20, "reserved_quantity": 0},
                {"product_id": "P4", "warehouse_id": "WH1", "snapshot_date": date(2026, 3, 15), "on_hand_quantity": 20, "reserved_quantity": 0},
                {"product_id": "P5", "warehouse_id": "WH1", "snapshot_date": date(2026, 3, 15), "on_hand_quantity": 50, "reserved_quantity": 0},
            ],
            "replenishment_policies": [
                {"product_id": "P1", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100},
                {"product_id": "P2", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100},
                {"product_id": "P3", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100},
                {"product_id": "P4", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100},
                {"product_id": "P5", "warehouse_id": "WH1", "safety_stock": 10, "reorder_level": 30, "target_stock_level": 100.5},
            ],
            "sales_history": [
                _single_day_sale("P1", "WH1", date(2026, 3, 10), 60.0),
                _single_day_sale("P2", "WH1", date(2026, 3, 15), 60.0),
                _single_day_sale("P3", "WH1", date(2026, 3, 15), 60.0),
                _single_day_sale("P4", "WH1", date(2026, 3, 15), 60.0),
                _single_day_sale("P5", "WH1", date(2026, 3, 15), 120.0),
            ],
            "open_incoming_shipments": [],
            "historical_lead_times": [
                {"product_id": f"P{i}", "warehouse_id": "WH1", "avg_lead_time_days": 10.0, "po_count": 2}
                for i in range(1, 6)
            ],
            "latest_unit_costs": [
                {"product_id": "P1", "warehouse_id": "WH1", "unit_cost": 12.0},
                {"product_id": "P2", "warehouse_id": "WH1", "unit_cost": 18.5},
                # P3 missing pair cost -> falls back to product_latest_po=15.0
                {"product_id": "P4", "warehouse_id": "WH1", "unit_cost": 14.25},
                {"product_id": "P5", "warehouse_id": "WH1", "unit_cost": 10.0},
            ],
            "product_latest_unit_costs": [
                {"product_id": "P1", "unit_cost": 12.0},
                {"product_id": "P2", "unit_cost": 18.5},
                {"product_id": "P3", "unit_cost": 15.0},
                {"product_id": "P4", "unit_cost": 14.25},
                {"product_id": "P5", "unit_cost": 10.0},
            ],
        },
        expected_agent_output={
            "status": "completed",
            "summary": "Replenishment requirement analysis completed successfully. Evaluated 5 product-warehouse pairs (5 requiring replenishment: 0 urgent, 5 standard, 0 preventive; 0 expedite, 0 covered_by_incoming, 0 no_replenishment_needed, 0 discontinued, 0 insufficient_data).",
            "data": {
                "record_count": 5,
                "as_of_date": "2026-03-15",
                "analysis_period_days": 30,
                "snapshot_dates_consistent": False,
                "warehouse_replenishment_summary": [
                    {"warehouse_id": "WH1", "warehouse_name": "WH1", "items_requiring_replenishment": 5, "total_recommended_units": 371, "total_estimated_cost": 5290.0, "total_required_volume_m3": 371.0, "projected_available_capacity_m3": 870.0, "warehouse_projected_data_complete": True, "capacity_feasible": True, "incomplete_quantity_items": 0, "incomplete_cost_items": 0, "incomplete_volume_items": 0},
                ],
                "replenishment_results": [
                    {"product_id": "P1", "product_name": "P1", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-10", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": True, "snapshot_age_days": 5, "on_hand_quantity": 20, "reserved_quantity": 0, "available_quantity": 20, "incoming_quantity": 0, "inventory_position": 20, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": True, "recommended_replenishment_quantity": 80, "quantity_complete": True, "unit_cost": 12.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 960.0, "required_volume_m3": 80.0, "urgent_low_stock_alert": False, "status": "replenishment_required", "insufficient_data_reason": None},
                    {"product_id": "P2", "product_name": "P2", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 20, "reserved_quantity": 0, "available_quantity": 20, "incoming_quantity": 0, "inventory_position": 20, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": True, "recommended_replenishment_quantity": 80, "quantity_complete": True, "unit_cost": 18.5, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 1480.0, "required_volume_m3": 80.0, "urgent_low_stock_alert": False, "status": "replenishment_required", "insufficient_data_reason": None},
                    {"product_id": "P3", "product_name": "P3", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 20, "reserved_quantity": 0, "available_quantity": 20, "incoming_quantity": 0, "inventory_position": 20, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": True, "recommended_replenishment_quantity": 80, "quantity_complete": True, "unit_cost": 15.0, "unit_cost_source": "product_latest_po", "estimated_replenishment_cost": 1200.0, "required_volume_m3": 80.0, "urgent_low_stock_alert": False, "status": "replenishment_required", "insufficient_data_reason": None},
                    {"product_id": "P4", "product_name": "P4", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 20, "reserved_quantity": 0, "available_quantity": 20, "incoming_quantity": 0, "inventory_position": 20, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100, "average_daily_demand": 2.0, "demand_classification": "medium_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 30.0, "preventive_reorder_threshold": None, "effective_reorder_point": 30.0, "replenishment_required": True, "recommended_replenishment_quantity": 80, "quantity_complete": True, "unit_cost": 14.25, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 1140.0, "required_volume_m3": 80.0, "urgent_low_stock_alert": False, "status": "replenishment_required", "insufficient_data_reason": None},
                    {"product_id": "P5", "product_name": "P5", "category": "General", "warehouse_id": "WH1", "snapshot_date": "2026-03-15", "analysis_as_of_date": "2026-03-15", "is_stale_snapshot": False, "snapshot_age_days": 0, "on_hand_quantity": 50, "reserved_quantity": 0, "available_quantity": 50, "incoming_quantity": 0, "inventory_position": 50, "safety_stock": 10, "configured_reorder_level": 30, "target_stock_level": 100.5, "average_daily_demand": 4.0, "demand_classification": "fast_moving", "lead_time_days": 10.0, "lead_time_source": "pair_historical_po", "calculated_reorder_point": 50.0, "preventive_reorder_threshold": 20.1, "effective_reorder_point": 50.0, "replenishment_required": True, "recommended_replenishment_quantity": 51, "quantity_complete": True, "unit_cost": 10.0, "unit_cost_source": "pair_latest_po", "estimated_replenishment_cost": 510.0, "required_volume_m3": 51.0, "urgent_low_stock_alert": False, "status": "replenishment_required", "insufficient_data_reason": None},
                ],
            },
            "metrics": {"record_count": 5, "items_requiring_replenishment": 5, "urgent_count": 0, "expedite_count": 0, "replenishment_required_count": 5, "preventive_count": 0, "covered_by_incoming_count": 0, "no_replenishment_needed_count": 0, "discontinued_count": 0, "insufficient_data_count": 0, "total_recommended_units": 371, "total_estimated_cost": 5290.0, "total_required_volume_m3": 371.0, "capacity_infeasible_warehouses": 0, "capacity_unknown_warehouses": 0, "incomplete_quantity_items": 0, "incomplete_cost_items": 0, "incomplete_volume_items": 0, "stale_snapshot_items": 1},
            "findings": [
                {"title": "Stale Inventory Snapshots Detected", "description": "1 product-warehouse pair(s) have latest snapshot dates older than analysis_as_of_date (2026-03-15).", "evidence": ["P1 @ WH1: snapshot_date=2026-03-10, age_days=5"]},
            ],
            "risks": [],
            "recommendations": [],
            "assumptions": [
                *cap8_assumptions,
                "Snapshot dates differed across pairs (2026-03-10 to 2026-03-15); 2026-03-15 was used as unified analysis_as_of_date while each pair retains its actual snapshot_date and snapshot_age_days.",
            ],
            "errors": [],
        },
        expected_recommendation_classes=(),
        subcases=(
            _sc("SC_CAP08_STALE_SNAPSHOT_AGE_DISCLOSED", "BA_CAP08_STALE_SNAPSHOT_AND_COST_FALLBACK", "EXEC_24", "replenishment_requirement_analysis", "option_b", "stale snapshot computes snapshot_age_days=5 relative to unified analysis_as_of_date and discloses in findings/assumptions", ("P1@WH1",), check_findings=True),
            _sc("SC_CAP08_PAIR_COST_BEFORE_PRODUCT_FALLBACK", "BA_CAP08_STALE_SNAPSHOT_AND_COST_FALLBACK", "EXEC_24", "replenishment_requirement_analysis", "option_b", "pair_latest_po unit cost takes precedence over product fallback", ("P2@WH1",)),
            _sc("SC_CAP08_PRODUCT_LATEST_PO_COST_FALLBACK", "BA_CAP08_STALE_SNAPSHOT_AND_COST_FALLBACK", "EXEC_24", "replenishment_requirement_analysis", "option_b", "product_latest_po cost fallback used when pair cost absent", ("P3@WH1",)),
            _sc("SC_CAP08_CANCELLED_PARTIAL_COST_ELIGIBLE_VS_FULLY_CANCELLED_EXCLUDED", "BA_CAP08_STALE_SNAPSHOT_AND_COST_FALLBACK", "EXEC_24", "replenishment_requirement_analysis", "option_b", "partially received cancelled PO unit cost 14.25 eligible while fully cancelled excluded", ("P4@WH1",)),
            _sc("SC_CAP08_FRACTIONAL_QTY_CEIL", "BA_CAP08_STALE_SNAPSHOT_AND_COST_FALLBACK", "EXEC_24", "replenishment_requirement_analysis", "option_b", "fractional target 100.5 - 50 = 50.5 ceiled to 51 units", ("P5@WH1",), summary_record_keys=("WH1",), check_metrics=True),
        ),
    )

    return (
        exec_01,
        exec_02,
        exec_03,
        exec_04,
        exec_05,
        exec_06,
        exec_07,
        exec_08,
        exec_09,
        exec_10,
        exec_11,
        exec_12,
        exec_13,
        exec_14a,
        exec_14b,
        exec_15a,
        exec_15b,
        exec_16,
        exec_17a,
        exec_17b,
        exec_18,
        exec_19,
        exec_20,
        exec_21,
        exec_22,
        exec_23,
        exec_24,
    )


BUSINESS_ACCURACY_EXECUTIONS: tuple[BusinessAccuracyExecution, ...] = (
    _build_executions()
)


def get_all_executions() -> list[BusinessAccuracyExecution]:
    """Return all 27 controlled Phase 2 executions in canonical order."""
    return list(BUSINESS_ACCURACY_EXECUTIONS)


def get_execution_by_id(execution_id: str) -> BusinessAccuracyExecution:
    """Return a single execution by ID."""
    for execution in BUSINESS_ACCURACY_EXECUTIONS:
        if execution.execution_id == execution_id:
            return execution
    raise KeyError(f"Unknown execution_id: {execution_id!r}")


def get_parent_scenario_ids() -> list[str]:
    """Return the 24 unique parent scenario IDs in canonical order."""
    seen: list[str] = []
    for execution in BUSINESS_ACCURACY_EXECUTIONS:
        if execution.parent_scenario_id not in seen:
            seen.append(execution.parent_scenario_id)
    return seen


def get_all_subcases() -> list[SubcaseSpec]:
    """Return all 113 unique subcases across all 27 executions."""
    subcases: list[SubcaseSpec] = []
    for execution in BUSINESS_ACCURACY_EXECUTIONS:
        subcases.extend(execution.subcases)
    return subcases
