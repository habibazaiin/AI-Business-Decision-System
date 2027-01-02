
from datetime import timedelta
from decimal import Decimal
import math


_BOUNDARY_REL_TOL = 1e-12
_BOUNDARY_ABS_TOL = 1e-12


def _is_at_or_below(value: float, threshold: float) -> bool:
    """Compare value <= threshold while tolerating tiny IEEE-754 representation error."""
    return value <= threshold or math.isclose(
        value,
        threshold,
        rel_tol=_BOUNDARY_REL_TOL,
        abs_tol=_BOUNDARY_ABS_TOL,
    )


class ReorderPointService:

    def __init__(self, repository):
        self.repository = repository

    def monitor_reorder_points(
        self,
        analysis_period_days: int = 30,
        fast_moving_daily_demand_threshold: float = 2.5,
        slow_moving_daily_demand_threshold: float = 1.0,
        preventive_consumption_threshold: float = 0.8,
        near_reorder_buffer_pct: float = 0.15,
        default_lead_time_days: float | None = None,
    ) -> list[dict]:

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

        if near_reorder_buffer_pct < 0:
            raise ValueError(
                "near_reorder_buffer_pct must be non-negative"
            )

        if default_lead_time_days is not None and default_lead_time_days < 0:
            raise ValueError(
                "default_lead_time_days must be non-negative"
            )

        snapshots = self.repository.get_latest_snapshots()

        if not snapshots:
            return []

        policies = self.repository.get_replenishment_policies()
        policy_map = {
            (policy["product_id"], policy["warehouse_id"]): policy
            for policy in policies
        }

        snapshot_dates = [
            row["snapshot_date"] for row in snapshots
        ]
        earliest_date = min(snapshot_dates)
        latest_date = max(snapshot_dates)

        sales_start = earliest_date - timedelta(
            days=analysis_period_days - 1
        )

        sales = self.repository.get_sales_history(
            start_date=sales_start,
            end_date=latest_date,
        )

        shipments = self.repository.get_open_incoming_shipments(
            as_of_date=earliest_date
        )

        historical_lead_times = (
            self.repository.get_historical_lead_times()
        )

        # Index sales by (product_id, warehouse_id)
        sales_by_pair: dict[tuple, list[dict]] = {}
        for sale in sales:
            pair = (sale["product_id"], sale["warehouse_id"])
            sales_by_pair.setdefault(pair, []).append(sale)

        # Index shipments by (product_id, warehouse_id)
        shipments_by_pair: dict[tuple, list[dict]] = {}
        for shipment in shipments:
            pair = (shipment["product_id"], shipment["warehouse_id"])
            shipments_by_pair.setdefault(pair, []).append(shipment)

        # Build pair-level and weighted product-level historical lead times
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

        results = []

        for snapshot in snapshots:
            product_id = snapshot["product_id"]
            warehouse_id = snapshot["warehouse_id"]
            as_of_date = snapshot["snapshot_date"]

            on_hand = snapshot["on_hand_quantity"]
            reserved = snapshot["reserved_quantity"]
            available = on_hand - reserved

            pair = (product_id, warehouse_id)

            # Incoming open purchase orders arriving on or after as_of_date
            incoming_quantity = sum(
                max(
                    shipment["ordered_quantity"]
                    - (shipment.get("received_quantity") or 0),
                    0,
                )
                for shipment in shipments_by_pair.get(pair, [])
                if shipment["expected_arrival_date"] >= as_of_date
            )
            inventory_position = available + incoming_quantity

            # Policy extraction & validation
            policy = policy_map.get(pair)
            safety_stock = None
            configured_reorder_level = None
            target_stock_level = None
            policy_error = None

            if policy is None:
                policy_error = "missing_policy"
            else:
                safety_stock = policy.get("safety_stock")
                configured_reorder_level = policy.get("reorder_level")
                target_stock_level = policy.get("target_stock_level")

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
                    policy_error = "invalid_policy"

            # Demand calculation & classification (Conservative Approach)
            pair_window_start = as_of_date - timedelta(
                days=analysis_period_days - 1
            )
            pair_sales = [
                sale
                for sale in sales_by_pair.get(pair, [])
                if pair_window_start <= sale["movement_day"] <= as_of_date
            ]

            has_sales_records = bool(pair_sales)
            raw_average_daily_demand = None
            average_daily_demand = None
            demand_classification = "insufficient_data"

            if has_sales_records:
                total_sales = sum(
                    float(sale["daily_sales_quantity"])
                    for sale in pair_sales
                )
                if total_sales <= 0:
                    raw_average_daily_demand = 0.0
                    average_daily_demand = 0
                    demand_classification = "insufficient_data"
                else:
                    raw_average_daily_demand = (
                        total_sales / analysis_period_days
                    )
                    average_daily_demand = round(
                        raw_average_daily_demand, 2
                    )
                    if (
                        raw_average_daily_demand
                        >= fast_moving_daily_demand_threshold
                    ):
                        demand_classification = "fast_moving"
                    elif (
                        raw_average_daily_demand
                        >= slow_moving_daily_demand_threshold
                    ):
                        demand_classification = "medium_moving"
                    else:
                        demand_classification = "slow_moving"

            # Lead time resolution hierarchy (no invented values)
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

            # Threshold calculations
            raw_calculated_rop = None
            calculated_reorder_point = None
            raw_preventive_threshold = None
            preventive_reorder_threshold = None
            raw_effective_rop = None
            effective_reorder_point = None

            if (
                policy_error is None
                and raw_average_daily_demand is not None
                and raw_average_daily_demand > 0
                and raw_lead_time is not None
            ):
                raw_calculated_rop = (
                    raw_average_daily_demand * raw_lead_time
                ) + float(safety_stock)
                calculated_reorder_point = round(raw_calculated_rop, 2)

            if (
                policy_error is None
                and demand_classification == "fast_moving"
                and target_stock_level is not None
                and target_stock_level > 0
            ):
                raw_preventive_threshold = float(
                    Decimal(str(target_stock_level))
                    * (
                        Decimal("1")
                        - Decimal(str(preventive_consumption_threshold))
                    )
                )
                preventive_reorder_threshold = round(
                    raw_preventive_threshold, 2
                )

            if raw_calculated_rop is not None:
                if (
                    demand_classification == "fast_moving"
                    and raw_preventive_threshold is not None
                ):
                    raw_effective_rop = max(
                        raw_calculated_rop,
                        raw_preventive_threshold,
                    )
                else:
                    raw_effective_rop = raw_calculated_rop
                effective_reorder_point = round(raw_effective_rop, 2)

            # Non-conflicting status priority
            insufficient_data_reason = None

            if policy_error is not None:
                status = "insufficient_data"
                insufficient_data_reason = policy_error
            elif (safety_stock > 0 and available <= safety_stock) or available <= 0:
                status = "below_safety_stock"
            elif not has_sales_records:
                status = "insufficient_data"
                insufficient_data_reason = "missing_sales_data"
            elif raw_average_daily_demand <= 0:
                status = "insufficient_data"
                insufficient_data_reason = "no_sales"
            elif raw_lead_time is None:
                status = "insufficient_data"
                insufficient_data_reason = "missing_lead_time"
            elif inventory_position <= raw_calculated_rop:
                status = "reorder_required"
            elif (
                demand_classification == "fast_moving"
                and raw_preventive_threshold is not None
                and _is_at_or_below(
                    inventory_position, raw_preventive_threshold
                )
            ):
                status = "preventive_reorder"
            elif (
                available <= raw_effective_rop
                and inventory_position > raw_effective_rop
            ):
                status = "on_order_below_reorder"
            elif (
                demand_classification in ("fast_moving", "medium_moving")
                and inventory_position
                <= raw_effective_rop * (1.0 + near_reorder_buffer_pct)
            ):
                status = "near_reorder"
            else:
                status = "healthy"

            results.append({
                "product_id": product_id,
                "warehouse_id": warehouse_id,
                "as_of_date": as_of_date,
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
                "preventive_reorder_threshold": preventive_reorder_threshold,
                "effective_reorder_point": effective_reorder_point,
                "status": status,
                "insufficient_data_reason": insufficient_data_reason,
            })

        return results
