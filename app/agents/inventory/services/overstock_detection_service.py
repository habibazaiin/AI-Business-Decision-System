
from datetime import timedelta


class OverstockDetectionService:

    def __init__(self, repository):
        self.repository = repository

    def detect_overstock(
        self,
        analysis_period_days: int = 30,
        max_days_of_supply: int = 120,
    ) -> list[dict]:

        if analysis_period_days <= 0:
            raise ValueError("analysis_period_days must be positive")

        if max_days_of_supply <= 0:
            raise ValueError("max_days_of_supply must be positive")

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

        sales_by_pair: dict[tuple, list[dict]] = {}
        for sale in sales:
            pair = (sale["product_id"], sale["warehouse_id"])
            sales_by_pair.setdefault(pair, []).append(sale)

        results = []

        for snapshot in snapshots:
            product_id = snapshot["product_id"]
            warehouse_id = snapshot["warehouse_id"]
            as_of_date = snapshot["snapshot_date"]

            on_hand = snapshot["on_hand_quantity"]
            reserved = snapshot["reserved_quantity"]
            available = on_hand - reserved

            policy = policy_map.get((product_id, warehouse_id))
            target_stock_level = (
                policy.get("target_stock_level")
                if policy is not None
                else None
            )
            has_policy = target_stock_level is not None

            excess_over_target = (
                max(available - target_stock_level, 0)
                if has_policy
                else None
            )

            row_sales_start = as_of_date - timedelta(
                days=analysis_period_days - 1
            )

            pair_sales = [
                sale
                for sale in sales_by_pair.get(
                    (product_id, warehouse_id), []
                )
                if row_sales_start <= sale["movement_day"] <= as_of_date
            ]

            average_daily_demand = None
            days_of_supply = None
            raw_days_of_supply = None
            has_demand = False

            if pair_sales:
                total_sales = sum(
                    float(sale["daily_sales_quantity"])
                    for sale in pair_sales
                )

                if total_sales <= 0:
                    average_daily_demand = 0
                else:
                    raw_average_daily_demand = (
                        total_sales / analysis_period_days
                    )
                    average_daily_demand = round(
                        raw_average_daily_demand, 2
                    )
                    raw_days_of_supply = (
                        0.0
                        if available <= 0
                        else available / raw_average_daily_demand
                    )
                    days_of_supply = round(raw_days_of_supply, 2)
                    has_demand = True

            if available <= 0:
                status = "healthy"
                overstock_reason = None
            else:
                exceeds_target = (
                    has_policy and available > target_stock_level
                )
                exceeds_dos = (
                    has_demand
                    and raw_days_of_supply > max_days_of_supply
                )

                if exceeds_target and exceeds_dos:
                    status = "overstock"
                    overstock_reason = "both"
                elif exceeds_target:
                    status = "overstock"
                    overstock_reason = "exceeds_target_stock"
                elif exceeds_dos:
                    status = "overstock"
                    overstock_reason = "exceeds_days_of_supply"
                elif not has_policy and not has_demand:
                    status = "insufficient_data"
                    overstock_reason = None
                else:
                    status = "healthy"
                    overstock_reason = None

            results.append({
                "product_id": product_id,
                "warehouse_id": warehouse_id,
                "as_of_date": as_of_date,
                "on_hand_quantity": on_hand,
                "reserved_quantity": reserved,
                "available_quantity": available,
                "target_stock_level": target_stock_level,
                "excess_over_target": excess_over_target,
                "average_daily_demand": average_daily_demand,
                "days_of_supply": days_of_supply,
                "status": status,
                "overstock_reason": overstock_reason,
            })

        return results
