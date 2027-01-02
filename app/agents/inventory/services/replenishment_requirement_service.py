
import math
from datetime import timedelta

from app.agents.inventory.services.warehouse_capacity_service import (
    VALID_OPEN_PO_STATUSES,
    WarehouseCapacityService,
)


class _InMemoryWarehouseCapacityRepository:
    """Zero-DB adapter satisfying WarehouseCapacityService's 4-method interface."""

    def __init__(
        self,
        warehouses: list[dict],
        snapshots: list[dict],
        products: list[dict],
        open_shipments: list[dict],
    ):
        self._warehouses = warehouses
        self._snapshots = snapshots
        self._products = products
        self._open_shipments = open_shipments

    def get_warehouses(self) -> list[dict]:
        return self._warehouses

    def get_latest_snapshots(self) -> list[dict]:
        return self._snapshots

    def get_products_catalog(self) -> list[dict]:
        return self._products

    def get_open_incoming_shipments(self, as_of_date) -> list[dict]:
        return self._open_shipments


class ReplenishmentRequirementService:

    def __init__(self, repository):
        self.repository = repository

    def analyze_replenishment_requirements(
        self,
        analysis_period_days: int = 30,
        fast_moving_daily_demand_threshold: float = 2.5,
        slow_moving_daily_demand_threshold: float = 1.0,
        preventive_consumption_threshold: float = 0.8,
        default_lead_time_days: float | None = None,
    ) -> dict:

        if analysis_period_days <= 0:
            raise ValueError("analysis_period_days must be positive")

        if slow_moving_daily_demand_threshold <= 0:
            raise ValueError(
                "slow_moving_daily_demand_threshold must be positive"
            )

        if (
            fast_moving_daily_demand_threshold
            <= slow_moving_daily_demand_threshold
        ):
            raise ValueError(
                "fast_moving_daily_demand_threshold must be greater than "
                "slow_moving_daily_demand_threshold"
            )

        if not (0 < preventive_consumption_threshold < 1):
            raise ValueError(
                "preventive_consumption_threshold must be in (0, 1)"
            )

        if default_lead_time_days is not None and default_lead_time_days < 0:
            raise ValueError(
                "default_lead_time_days must be non-negative"
            )

        warehouses = self.repository.get_warehouses()
        products = self.repository.get_products_catalog()
        snapshots = self.repository.get_latest_snapshots()
        policies = self.repository.get_replenishment_policies()
        historical_lead_times = (
            self.repository.get_historical_lead_times()
        )
        pair_unit_cost_rows = self.repository.get_latest_unit_costs()
        product_unit_cost_rows = (
            self.repository.get_product_latest_unit_costs()
        )

        warehouse_map = {w["warehouse_id"]: w for w in warehouses}
        product_map = {p["product_id"]: p for p in products}
        snapshot_map = {
            (s["product_id"], s["warehouse_id"]): s for s in snapshots
        }
        policy_map = {
            (p["product_id"], p["warehouse_id"]): p for p in policies
        }

        distinct_snapshot_dates = {
            row["snapshot_date"]
            for row in snapshots
            if row.get("snapshot_date") is not None
        }
        analysis_as_of_date = (
            max(distinct_snapshot_dates)
            if distinct_snapshot_dates
            else None
        )
        earliest_snapshot_date = (
            min(distinct_snapshot_dates)
            if distinct_snapshot_dates
            else None
        )
        snapshot_dates_consistent = len(distinct_snapshot_dates) <= 1

        if earliest_snapshot_date is not None and analysis_as_of_date is not None:
            sales_start = earliest_snapshot_date - timedelta(
                days=analysis_period_days - 1
            )
            sales = self.repository.get_sales_history(
                start_date=sales_start,
                end_date=analysis_as_of_date,
            )
            open_shipments = self.repository.get_open_incoming_shipments(
                as_of_date=analysis_as_of_date
            )
        else:
            sales = []
            open_shipments = []

        # Reuse WarehouseCapacityService via zero-DB in-memory adapter
        capacity_adapter = _InMemoryWarehouseCapacityRepository(
            warehouses=warehouses,
            snapshots=snapshots,
            products=products,
            open_shipments=open_shipments,
        )
        capacity_analysis = WarehouseCapacityService(
            repository=capacity_adapter
        ).analyze_capacity()
        warehouse_capacity_map = {
            row["warehouse_id"]: row
            for row in capacity_analysis["warehouse_results"]
        }

        # Index sales and open shipments
        sales_by_pair: dict[tuple, list[dict]] = {}
        for sale in sales:
            pair = (sale["product_id"], sale["warehouse_id"])
            sales_by_pair.setdefault(pair, []).append(sale)

        shipments_by_pair: dict[tuple, list[dict]] = {}
        for shipment in open_shipments:
            pair = (shipment["product_id"], shipment["warehouse_id"])
            shipments_by_pair.setdefault(pair, []).append(shipment)

        # Build lead-time maps (identical to ReorderPointService)
        pair_lead_time_map: dict[tuple, float] = {}
        product_weighted_sum: dict[str, float] = {}
        product_weight_count: dict[str, int] = {}

        for row in historical_lead_times:
            avg_lt = row.get("avg_lead_time_days")
            if avg_lt is None:
                continue
            avg_lt_val = float(avg_lt)
            if avg_lt_val < 0:
                continue

            pair = (row["product_id"], row["warehouse_id"])
            pair_lead_time_map[pair] = avg_lt_val

            weight = int(row.get("po_count") or 1)
            if weight <= 0:
                weight = 1

            pid = row["product_id"]
            product_weighted_sum[pid] = (
                product_weighted_sum.get(pid, 0.0)
                + avg_lt_val * weight
            )
            product_weight_count[pid] = (
                product_weight_count.get(pid, 0) + weight
            )

        product_lead_time_map = {
            pid: product_weighted_sum[pid] / product_weight_count[pid]
            for pid in product_weighted_sum
        }

        # Build deterministic latest unit-cost maps (positive costs only)
        pair_unit_cost_map: dict[tuple, float] = {}
        for row in pair_unit_cost_rows:
            cost = row.get("unit_cost")
            if cost is not None and float(cost) > 0:
                pair_unit_cost_map[
                    (row["product_id"], row["warehouse_id"])
                ] = float(cost)

        product_unit_cost_map: dict[str, float] = {}
        for row in product_unit_cost_rows:
            cost = row.get("unit_cost")
            if cost is not None and float(cost) > 0:
                product_unit_cost_map[row["product_id"]] = float(cost)

        # Expected product-warehouse universe: (products x warehouses) U snapshots
        expected_pairs: set[tuple[str, str]] = {
            (p["product_id"], w["warehouse_id"])
            for p in products
            for w in warehouses
        }
        expected_pairs.update(snapshot_map.keys())
        sorted_pairs = sorted(expected_pairs)

        replenishment_results = []

        for product_id, warehouse_id in sorted_pairs:
            pair = (product_id, warehouse_id)
            product = product_map.get(product_id)
            warehouse = warehouse_map.get(warehouse_id)
            snapshot = snapshot_map.get(pair)
            policy = policy_map.get(pair)

            product_name = (
                product.get("product_name")
                if product is not None
                else None
            )
            category = (
                product.get("category") if product is not None else None
            )
            is_active = (
                product.get("is_active") if product is not None else None
            )
            raw_unit_vol = (
                product.get("volume_m3") if product is not None else None
            )
            unit_volume_m3 = (
                float(raw_unit_vol)
                if raw_unit_vol is not None and float(raw_unit_vol) > 0
                else None
            )

            # Snapshot date & age relative to unified analysis_as_of_date
            snapshot_date = (
                snapshot.get("snapshot_date")
                if snapshot is not None
                else None
            )
            if (
                snapshot_date is not None
                and analysis_as_of_date is not None
            ):
                snapshot_age_days = (
                    analysis_as_of_date - snapshot_date
                ).days
                is_stale_snapshot = snapshot_date < analysis_as_of_date
            else:
                snapshot_age_days = None
                is_stale_snapshot = None

            # Incoming shipments validated defensively against analysis_as_of_date
            incoming_quantity = 0
            for shipment in shipments_by_pair.get(pair, []):
                po_status = (
                    str(shipment.get("status", "")).strip().lower()
                )
                if po_status not in VALID_OPEN_PO_STATUSES:
                    continue
                arrival_date = shipment.get("expected_arrival_date")
                if (
                    analysis_as_of_date is not None
                    and (
                        arrival_date is None
                        or arrival_date < analysis_as_of_date
                    )
                ):
                    continue
                outstanding = shipment["ordered_quantity"] - (
                    shipment.get("received_quantity") or 0
                )
                if outstanding <= 0:
                    continue
                incoming_quantity += outstanding

            on_hand = (
                snapshot["on_hand_quantity"]
                if snapshot is not None
                else None
            )
            reserved = (
                snapshot["reserved_quantity"]
                if snapshot is not None
                else None
            )
            available = (
                on_hand - reserved
                if on_hand is not None and reserved is not None
                else None
            )
            inventory_position = (
                available + incoming_quantity
                if available is not None
                else None
            )

            safety_stock = (
                policy.get("safety_stock") if policy is not None else None
            )
            configured_reorder_level = (
                policy.get("reorder_level") if policy is not None else None
            )
            target_stock_level = (
                policy.get("target_stock_level")
                if policy is not None
                else None
            )

            # Unit cost resolution
            if pair in pair_unit_cost_map:
                unit_cost = round(pair_unit_cost_map[pair], 2)
                raw_unit_cost = pair_unit_cost_map[pair]
                unit_cost_source = "pair_latest_po"
            elif product_id in product_unit_cost_map:
                unit_cost = round(product_unit_cost_map[product_id], 2)
                raw_unit_cost = product_unit_cost_map[product_id]
                unit_cost_source = "product_latest_po"
            else:
                unit_cost = None
                raw_unit_cost = None
                unit_cost_source = None

            # Lead time resolution
            if pair in pair_lead_time_map:
                raw_lead_time = pair_lead_time_map[pair]
                lead_time_source = "pair_historical_po"
            elif product_id in product_lead_time_map:
                raw_lead_time = product_lead_time_map[product_id]
                lead_time_source = "product_historical_po"
            elif default_lead_time_days is not None:
                raw_lead_time = float(default_lead_time_days)
                lead_time_source = "caller_default"
            else:
                raw_lead_time = None
                lead_time_source = None

            lead_time_days = (
                round(raw_lead_time, 2)
                if raw_lead_time is not None
                else None
            )

            # Per-pair demand window anchored to pair's own snapshot_date
            has_sales_records = False
            raw_avg_daily_demand = None
            average_daily_demand = None
            demand_classification = "insufficient_data"

            if snapshot_date is not None:
                pair_window_start = snapshot_date - timedelta(
                    days=analysis_period_days - 1
                )
                pair_sales = [
                    sale
                    for sale in sales_by_pair.get(pair, [])
                    if pair_window_start
                    <= sale["movement_day"]
                    <= snapshot_date
                ]
                has_sales_records = bool(pair_sales)
                if has_sales_records:
                    total_sales = sum(
                        float(sale["daily_sales_quantity"])
                        for sale in pair_sales
                    )
                    if total_sales <= 0:
                        raw_avg_daily_demand = 0.0
                        average_daily_demand = 0
                    else:
                        raw_avg_daily_demand = (
                            total_sales / analysis_period_days
                        )
                        average_daily_demand = round(
                            raw_avg_daily_demand, 2
                        )
                        if (
                            raw_avg_daily_demand
                            >= fast_moving_daily_demand_threshold
                        ):
                            demand_classification = "fast_moving"
                        elif (
                            raw_avg_daily_demand
                            >= slow_moving_daily_demand_threshold
                        ):
                            demand_classification = "medium_moving"
                        else:
                            demand_classification = "slow_moving"

            # Evaluate status & quantity according to approved precedence
            calculated_reorder_point = None
            preventive_reorder_threshold = None
            effective_reorder_point = None
            urgent_low_stock_alert = False
            insufficient_data_reason = None
            replenishment_required = None
            recommended_qty = None
            quantity_complete = False

            if product is None or is_active is None:
                status = "insufficient_data"
                insufficient_data_reason = "missing_product_metadata"
            elif warehouse is None:
                status = "insufficient_data"
                insufficient_data_reason = "missing_warehouse_metadata"
            elif is_active is False:
                status = "not_applicable_discontinued"
                replenishment_required = False
                recommended_qty = 0
                quantity_complete = True
            elif snapshot is None:
                status = "insufficient_data"
                insufficient_data_reason = "missing_snapshot"
            elif policy is None:
                status = "insufficient_data"
                insufficient_data_reason = "missing_policy"
            else:
                has_negative = (
                    safety_stock is None
                    or safety_stock < 0
                    or (
                        configured_reorder_level is not None
                        and configured_reorder_level < 0
                    )
                    or (
                        target_stock_level is not None
                        and target_stock_level < 0
                    )
                )
                is_all_zero_inactive = (
                    safety_stock == 0
                    and (
                        configured_reorder_level is None
                        or configured_reorder_level == 0
                    )
                    and (
                        target_stock_level is None
                        or target_stock_level == 0
                    )
                )

                if has_negative or is_all_zero_inactive:
                    status = "insufficient_data"
                    insufficient_data_reason = "invalid_policy"
                else:
                    physical_below_safety_stock = (
                        (safety_stock > 0 and available <= safety_stock)
                        or available <= 0
                    )

                    if not has_sales_records:
                        status = "insufficient_data"
                        insufficient_data_reason = "missing_sales_data"
                        urgent_low_stock_alert = (
                            physical_below_safety_stock
                        )
                    elif raw_avg_daily_demand <= 0:
                        status = "insufficient_data"
                        insufficient_data_reason = "no_sales"
                        urgent_low_stock_alert = (
                            physical_below_safety_stock
                        )
                    elif raw_lead_time is None:
                        status = "insufficient_data"
                        insufficient_data_reason = "missing_lead_time"
                        urgent_low_stock_alert = (
                            physical_below_safety_stock
                        )
                    else:
                        raw_calc_rop = (
                            raw_avg_daily_demand * raw_lead_time
                        ) + float(safety_stock)
                        calculated_reorder_point = round(raw_calc_rop, 2)

                        raw_prev_threshold = None
                        if (
                            demand_classification == "fast_moving"
                            and target_stock_level is not None
                            and target_stock_level > 0
                        ):
                            raw_prev_threshold = float(
                                target_stock_level
                            ) * (1.0 - preventive_consumption_threshold)
                            preventive_reorder_threshold = round(
                                raw_prev_threshold, 2
                            )

                        raw_effective_rop = (
                            max(raw_calc_rop, raw_prev_threshold)
                            if raw_prev_threshold is not None
                            else raw_calc_rop
                        )
                        effective_reorder_point = round(
                            raw_effective_rop, 2
                        )

                        triggered = (
                            physical_below_safety_stock
                            or inventory_position <= raw_effective_rop
                        )

                        if triggered:
                            urgent_low_stock_alert = (
                                physical_below_safety_stock
                            )
                            if (
                                target_stock_level is None
                                or target_stock_level <= 0
                            ):
                                status = "insufficient_data"
                                insufficient_data_reason = (
                                    "missing_target_stock_level"
                                )
                            elif (
                                target_stock_level <= raw_effective_rop
                                or target_stock_level <= safety_stock
                            ):
                                status = "insufficient_data"
                                insufficient_data_reason = "invalid_policy"
                            elif physical_below_safety_stock:
                                if (
                                    inventory_position
                                    >= target_stock_level
                                ):
                                    status = "expedite_incoming_order"
                                    replenishment_required = False
                                    recommended_qty = 0
                                    quantity_complete = True
                                else:
                                    status = "urgent_replenishment"
                                    replenishment_required = True
                                    recommended_qty = max(
                                        int(
                                            math.ceil(
                                                target_stock_level
                                                - inventory_position
                                            )
                                        ),
                                        1,
                                    )
                                    quantity_complete = True
                            elif inventory_position <= raw_calc_rop:
                                status = "replenishment_required"
                                replenishment_required = True
                                recommended_qty = max(
                                    int(
                                        math.ceil(
                                            target_stock_level
                                            - inventory_position
                                        )
                                    ),
                                    1,
                                )
                                quantity_complete = True
                            else:
                                status = "preventive_replenishment"
                                replenishment_required = True
                                recommended_qty = max(
                                    int(
                                        math.ceil(
                                            target_stock_level
                                            - inventory_position
                                        )
                                    ),
                                    1,
                                )
                                quantity_complete = True
                        elif (
                            available <= raw_effective_rop
                            and inventory_position > raw_effective_rop
                        ):
                            status = "covered_by_incoming_orders"
                            replenishment_required = False
                            recommended_qty = 0
                            quantity_complete = True
                        else:
                            status = "no_replenishment_needed"
                            replenishment_required = False
                            recommended_qty = 0
                            quantity_complete = True

            # Cost & volume per item
            if recommended_qty is None:
                estimated_cost = None
                required_volume_m3 = None
            elif recommended_qty == 0:
                estimated_cost = 0.0
                required_volume_m3 = 0.0
            else:
                estimated_cost = (
                    round(recommended_qty * raw_unit_cost, 2)
                    if raw_unit_cost is not None
                    else None
                )
                required_volume_m3 = (
                    round(recommended_qty * unit_volume_m3, 4)
                    if unit_volume_m3 is not None
                    else None
                )

            replenishment_results.append({
                "product_id": product_id,
                "product_name": product_name,
                "category": category,
                "warehouse_id": warehouse_id,
                "snapshot_date": snapshot_date,
                "analysis_as_of_date": analysis_as_of_date,
                "is_stale_snapshot": is_stale_snapshot,
                "snapshot_age_days": snapshot_age_days,
                "on_hand_quantity": on_hand,
                "reserved_quantity": reserved,
                "available_quantity": available,
                "incoming_quantity": incoming_quantity,
                "inventory_position": inventory_position,
                "safety_stock": safety_stock,
                "configured_reorder_level": configured_reorder_level,
                "target_stock_level": target_stock_level,
                "average_daily_demand": average_daily_demand,
                "demand_classification": demand_classification,
                "lead_time_days": lead_time_days,
                "lead_time_source": lead_time_source,
                "calculated_reorder_point": calculated_reorder_point,
                "preventive_reorder_threshold": (
                    preventive_reorder_threshold
                ),
                "effective_reorder_point": effective_reorder_point,
                "replenishment_required": replenishment_required,
                "recommended_replenishment_quantity": recommended_qty,
                "quantity_complete": quantity_complete,
                "unit_cost": unit_cost,
                "unit_cost_source": unit_cost_source,
                "estimated_replenishment_cost": estimated_cost,
                "required_volume_m3": required_volume_m3,
                "urgent_low_stock_alert": urgent_low_stock_alert,
                "status": status,
                "insufficient_data_reason": insufficient_data_reason,
            })

        return self._build_payload(
            replenishment_results=replenishment_results,
            warehouses=warehouses,
            warehouse_capacity_map=warehouse_capacity_map,
            analysis_as_of_date=analysis_as_of_date,
            analysis_period_days=analysis_period_days,
            distinct_snapshot_dates=distinct_snapshot_dates,
            snapshot_dates_consistent=snapshot_dates_consistent,
        )

    def _build_payload(
        self,
        replenishment_results: list[dict],
        warehouses: list[dict],
        warehouse_capacity_map: dict[str, dict],
        analysis_as_of_date,
        analysis_period_days: int,
        distinct_snapshot_dates: set,
        snapshot_dates_consistent: bool,
    ) -> dict:
        status_counts = {
            "urgent_replenishment": 0,
            "expedite_incoming_order": 0,
            "replenishment_required": 0,
            "preventive_replenishment": 0,
            "covered_by_incoming_orders": 0,
            "no_replenishment_needed": 0,
            "not_applicable_discontinued": 0,
            "insufficient_data": 0,
        }
        for row in replenishment_results:
            status_counts[row["status"]] += 1

        items_by_wh: dict[str, list[dict]] = {}
        for row in replenishment_results:
            items_by_wh.setdefault(row["warehouse_id"], []).append(row)

        warehouse_replenishment_summary = []
        for wh in warehouses:
            wh_id = wh["warehouse_id"]
            wh_items = items_by_wh.get(wh_id, [])
            wh_cap = warehouse_capacity_map.get(wh_id)

            wh_incomplete_qty = sum(
                1 for r in wh_items if not r["quantity_complete"]
            )
            wh_incomplete_cost = sum(
                1
                for r in wh_items
                if r["recommended_replenishment_quantity"] is not None
                and r["recommended_replenishment_quantity"] > 0
                and r["estimated_replenishment_cost"] is None
            )
            wh_incomplete_vol = sum(
                1
                for r in wh_items
                if r["recommended_replenishment_quantity"] is not None
                and r["recommended_replenishment_quantity"] > 0
                and r["required_volume_m3"] is None
            )

            wh_total_units = (
                sum(
                    r["recommended_replenishment_quantity"]
                    for r in wh_items
                )
                if wh_incomplete_qty == 0
                else None
            )
            wh_total_cost = (
                round(
                    sum(
                        r["estimated_replenishment_cost"]
                        for r in wh_items
                    ),
                    2,
                )
                if wh_incomplete_qty == 0 and wh_incomplete_cost == 0
                else None
            )
            wh_total_vol = (
                round(
                    sum(r["required_volume_m3"] for r in wh_items),
                    4,
                )
                if wh_incomplete_qty == 0 and wh_incomplete_vol == 0
                else None
            )

            wh_proj_avail_cap = (
                wh_cap["projected_available_capacity_m3"]
                if wh_cap is not None
                else None
            )
            wh_proj_complete = (
                bool(wh_cap["projected_data_complete"])
                if wh_cap is not None
                else False
            )

            if (
                not wh_proj_complete
                or wh_proj_avail_cap is None
                or wh_total_vol is None
            ):
                capacity_feasible = None
            else:
                capacity_feasible = wh_total_vol <= wh_proj_avail_cap

            warehouse_replenishment_summary.append({
                "warehouse_id": wh_id,
                "warehouse_name": wh.get("warehouse_name"),
                "items_requiring_replenishment": sum(
                    1 for r in wh_items if r["replenishment_required"] is True
                ),
                "total_recommended_units": wh_total_units,
                "total_estimated_cost": wh_total_cost,
                "total_required_volume_m3": wh_total_vol,
                "projected_available_capacity_m3": wh_proj_avail_cap,
                "warehouse_projected_data_complete": wh_proj_complete,
                "capacity_feasible": capacity_feasible,
                "incomplete_quantity_items": wh_incomplete_qty,
                "incomplete_cost_items": wh_incomplete_cost,
                "incomplete_volume_items": wh_incomplete_vol,
            })

        # Network-level completeness & totals
        incomplete_quantity_items = sum(
            1 for r in replenishment_results if not r["quantity_complete"]
        )
        incomplete_cost_items = sum(
            1
            for r in replenishment_results
            if r["recommended_replenishment_quantity"] is not None
            and r["recommended_replenishment_quantity"] > 0
            and r["estimated_replenishment_cost"] is None
        )
        incomplete_volume_items = sum(
            1
            for r in replenishment_results
            if r["recommended_replenishment_quantity"] is not None
            and r["recommended_replenishment_quantity"] > 0
            and r["required_volume_m3"] is None
        )
        stale_snapshot_items = sum(
            1 for r in replenishment_results if r["is_stale_snapshot"] is True
        )
        items_requiring = sum(
            1
            for r in replenishment_results
            if r["replenishment_required"] is True
        )

        total_recommended_units = (
            sum(
                r["recommended_replenishment_quantity"]
                for r in replenishment_results
            )
            if incomplete_quantity_items == 0
            else None
        )
        total_estimated_cost = (
            round(
                sum(
                    r["estimated_replenishment_cost"]
                    for r in replenishment_results
                ),
                2,
            )
            if incomplete_quantity_items == 0 and incomplete_cost_items == 0
            else None
        )
        total_required_volume_m3 = (
            round(
                sum(
                    r["required_volume_m3"] for r in replenishment_results
                ),
                4,
            )
            if incomplete_quantity_items == 0
            and incomplete_volume_items == 0
            else None
        )

        infeasible_warehouses = [
            w
            for w in warehouse_replenishment_summary
            if w["capacity_feasible"] is False
        ]
        unknown_feasibility_warehouses = [
            w
            for w in warehouse_replenishment_summary
            if w["capacity_feasible"] is None
        ]

        metrics = {
            "record_count": len(replenishment_results),
            "items_requiring_replenishment": items_requiring,
            "urgent_count": status_counts["urgent_replenishment"],
            "expedite_count": status_counts["expedite_incoming_order"],
            "replenishment_required_count": status_counts[
                "replenishment_required"
            ],
            "preventive_count": status_counts["preventive_replenishment"],
            "covered_by_incoming_count": status_counts[
                "covered_by_incoming_orders"
            ],
            "no_replenishment_needed_count": status_counts[
                "no_replenishment_needed"
            ],
            "discontinued_count": status_counts[
                "not_applicable_discontinued"
            ],
            "insufficient_data_count": status_counts["insufficient_data"],
            "total_recommended_units": total_recommended_units,
            "total_estimated_cost": total_estimated_cost,
            "total_required_volume_m3": total_required_volume_m3,
            "capacity_infeasible_warehouses": len(infeasible_warehouses),
            "capacity_unknown_warehouses": len(
                unknown_feasibility_warehouses
            ),
            "incomplete_quantity_items": incomplete_quantity_items,
            "incomplete_cost_items": incomplete_cost_items,
            "incomplete_volume_items": incomplete_volume_items,
            "stale_snapshot_items": stale_snapshot_items,
        }

        findings = []
        risks = []
        recommendations = []

        urgent_blocked = [
            r
            for r in replenishment_results
            if r["status"] == "insufficient_data"
            and r["urgent_low_stock_alert"] is True
        ]
        if urgent_blocked:
            findings.append({
                "title": "Urgent Low Stock With Incomplete Demand or Policy Data",
                "description": (
                    f"{len(urgent_blocked)} product-warehouse pair(s) are at "
                    f"or below safety stock, but replenishment quantity could "
                    f"not be calculated due to incomplete data."
                ),
                "evidence": [
                    (
                        f"{r['product_id']} @ {r['warehouse_id']}: "
                        f"available={r['available_quantity']}, "
                        f"safety_stock={r['safety_stock']}, "
                        f"reason={r['insufficient_data_reason']}"
                    )
                    for r in urgent_blocked[:5]
                ],
            })
            risks.append(
                f"{len(urgent_blocked)} SKU-warehouse pair(s) are physically "
                f"at or below safety stock without sufficient data to compute "
                f"an automated replenishment quantity."
            )
            recommendations.append({
                "action": (
                    "Immediately perform manual replenishment review for "
                    "below-safety-stock items missing demand, lead-time, or "
                    "target-stock data."
                ),
                "reason": (
                    "Physical stock has breached safety stock even though "
                    "automated quantity calculation was blocked."
                ),
                "priority": "high",
            })

        urgent_items = [
            r
            for r in replenishment_results
            if r["status"] == "urgent_replenishment"
        ]
        if urgent_items:
            findings.append({
                "title": "Urgent Replenishment Requirements Identified",
                "description": (
                    f"{len(urgent_items)} product-warehouse pair(s) require "
                    f"urgent replenishment below safety stock."
                ),
                "evidence": [
                    (
                        f"{r['product_id']} @ {r['warehouse_id']}: "
                        f"recommended_qty={r['recommended_replenishment_quantity']}, "
                        f"inventory_position={r['inventory_position']}, "
                        f"target={r['target_stock_level']}"
                    )
                    for r in urgent_items[:5]
                ],
            })
            risks.append(
                f"{len(urgent_items)} SKU-warehouse pair(s) face immediate "
                f"stockout risk without urgent replenishment."
            )
            recommendations.append({
                "action": (
                    "Forward urgent replenishment requirements to purchasing "
                    "optimization and approval workflow."
                ),
                "reason": (
                    "Physical stock is at or below safety stock and open POs "
                    "do not reach target stock."
                ),
                "priority": "high",
            })

        expedite_items = [
            r
            for r in replenishment_results
            if r["status"] == "expedite_incoming_order"
        ]
        if expedite_items:
            findings.append({
                "title": "Incoming Purchase Orders Require Expediting",
                "description": (
                    f"{len(expedite_items)} product-warehouse pair(s) are "
                    f"below safety stock but already covered to target by "
                    f"open incoming orders."
                ),
                "evidence": [
                    (
                        f"{r['product_id']} @ {r['warehouse_id']}: "
                        f"available={r['available_quantity']}, "
                        f"incoming={r['incoming_quantity']}, "
                        f"target={r['target_stock_level']}"
                    )
                    for r in expedite_items[:5]
                ],
            })
            recommendations.append({
                "action": (
                    "Expedite existing open purchase orders instead of "
                    "creating duplicate replenishment orders."
                ),
                "reason": (
                    "Inventory position already meets target stock once "
                    "incoming shipments arrive."
                ),
                "priority": "high",
            })

        if infeasible_warehouses:
            findings.append({
                "title": "Replenishment Exceeds Projected Warehouse Capacity",
                "description": (
                    f"{len(infeasible_warehouses)} warehouse(s) lack "
                    f"sufficient projected storage space for total "
                    f"recommended replenishment volume."
                ),
                "evidence": [
                    (
                        f"{w['warehouse_id']}: required={w['total_required_volume_m3']} m3 "
                        f"> available={w['projected_available_capacity_m3']} m3"
                    )
                    for w in infeasible_warehouses
                ],
            })
            risks.append(
                f"Recommended replenishment volume exceeds projected "
                f"available space in {len(infeasible_warehouses)} warehouse(s)."
            )
            recommendations.append({
                "action": (
                    "Route capacity-constrained replenishment requirements "
                    "through the Optimization component for staggered delivery "
                    "or warehouse reallocation."
                ),
                "reason": (
                    "Executing full replenishment simultaneously would exceed "
                    "physical warehouse storage capacity."
                ),
                "priority": "high",
            })

        if stale_snapshot_items > 0:
            findings.append({
                "title": "Stale Inventory Snapshots Detected",
                "description": (
                    f"{stale_snapshot_items} product-warehouse pair(s) have "
                    f"latest snapshot dates older than analysis_as_of_date "
                    f"({analysis_as_of_date.isoformat() if analysis_as_of_date else None})."
                ),
                "evidence": [
                    (
                        f"{r['product_id']} @ {r['warehouse_id']}: "
                        f"snapshot_date={r['snapshot_date']}, "
                        f"age_days={r['snapshot_age_days']}"
                    )
                    for r in replenishment_results
                    if r["is_stale_snapshot"] is True
                ][:5],
            })

        if incomplete_quantity_items > 0:
            findings.append({
                "title": "Incomplete Replenishment Requirement Data",
                "description": (
                    f"{incomplete_quantity_items} product-warehouse pair(s) "
                    f"could not be fully evaluated for replenishment quantity."
                ),
                "evidence": [
                    (
                        f"{r['product_id']} @ {r['warehouse_id']}: "
                        f"reason={r['insufficient_data_reason']}"
                    )
                    for r in replenishment_results
                    if not r["quantity_complete"]
                ][:5],
            })

        assumptions = [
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
        if not snapshot_dates_consistent and distinct_snapshot_dates:
            min_d = min(distinct_snapshot_dates).isoformat()
            max_d = max(distinct_snapshot_dates).isoformat()
            assumptions.append(
                f"Snapshot dates differed across pairs ({min_d} to {max_d}); "
                f"{max_d} was used as unified analysis_as_of_date while each "
                f"pair retains its actual snapshot_date and snapshot_age_days."
            )

        summary = (
            f"Replenishment requirement analysis completed successfully. "
            f"Evaluated {len(replenishment_results)} product-warehouse pairs "
            f"({items_requiring} requiring replenishment: "
            f"{status_counts['urgent_replenishment']} urgent, "
            f"{status_counts['replenishment_required']} standard, "
            f"{status_counts['preventive_replenishment']} preventive; "
            f"{status_counts['expedite_incoming_order']} expedite, "
            f"{status_counts['covered_by_incoming_orders']} covered_by_incoming, "
            f"{status_counts['no_replenishment_needed']} no_replenishment_needed, "
            f"{status_counts['not_applicable_discontinued']} discontinued, "
            f"{status_counts['insufficient_data']} insufficient_data)."
        )

        return {
            "record_count": len(replenishment_results),
            "as_of_date": analysis_as_of_date,
            "analysis_period_days": analysis_period_days,
            "snapshot_dates_consistent": snapshot_dates_consistent,
            "replenishment_results": replenishment_results,
            "warehouse_replenishment_summary": (
                warehouse_replenishment_summary
            ),
            "summary": summary,
            "metrics": metrics,
            "findings": findings,
            "risks": risks,
            "recommendations": recommendations,
            "assumptions": assumptions,
        }
