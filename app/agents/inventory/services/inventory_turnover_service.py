
from datetime import timedelta
import math


_BOUNDARY_REL_TOL = 1e-12
_BOUNDARY_ABS_TOL = 1e-12


class InventoryTurnoverService:

    def __init__(self, repository):
        self.repository = repository

    def analyze_turnover(
        self,
        analysis_period_days: int = 30,
        low_turnover_threshold: float = 4.0,
        high_turnover_threshold: float = 12.0,
        minimum_snapshot_coverage: float = 0.8,
    ) -> list[dict]:

        if analysis_period_days <= 0:
            raise ValueError("analysis_period_days must be positive")

        if low_turnover_threshold <= 0:
            raise ValueError("low_turnover_threshold must be positive")

        if high_turnover_threshold <= low_turnover_threshold:
            raise ValueError(
                "high_turnover_threshold must be greater than "
                "low_turnover_threshold"
            )

        if not (0 < minimum_snapshot_coverage <= 1):
            raise ValueError(
                "minimum_snapshot_coverage must be in (0, 1]"
            )

        latest_snapshots = self.repository.get_latest_snapshots()

        if not latest_snapshots:
            return []

        snapshot_dates = [
            row["snapshot_date"] for row in latest_snapshots
        ]

        earliest_date = min(snapshot_dates)
        latest_date = max(snapshot_dates)

        window_start = earliest_date - timedelta(
            days=analysis_period_days - 1
        )

        daily_snapshots = self.repository.get_daily_snapshots(
            start_date=window_start,
            end_date=latest_date,
        )

        sales = self.repository.get_sales_history(
            start_date=window_start,
            end_date=latest_date,
        )

        snapshots_by_pair: dict[tuple, list[dict]] = {}
        for snap in daily_snapshots:
            pair = (snap["product_id"], snap["warehouse_id"])
            snapshots_by_pair.setdefault(pair, []).append(snap)

        sales_by_pair: dict[tuple, list[dict]] = {}
        for sale in sales:
            pair = (sale["product_id"], sale["warehouse_id"])
            sales_by_pair.setdefault(pair, []).append(sale)

        results = []

        for latest in latest_snapshots:
            product_id = latest["product_id"]
            warehouse_id = latest["warehouse_id"]
            as_of_date = latest["snapshot_date"]

            pair_window_start = as_of_date - timedelta(
                days=analysis_period_days - 1
            )

            # Deduplicate daily snapshots per date, keeping the latest snapshot_id.
            daily_by_date: dict = {}
            for snap in snapshots_by_pair.get((product_id, warehouse_id), []):
                snap_date = snap["snapshot_date"]
                if not (pair_window_start <= snap_date <= as_of_date):
                    continue

                existing = daily_by_date.get(snap_date)
                if existing is None or snap.get("snapshot_id", 0) >= existing.get(
                    "snapshot_id", 0
                ):
                    daily_by_date[snap_date] = snap

            snapshot_days_count = len(daily_by_date)
            snapshot_coverage = snapshot_days_count / analysis_period_days

            if snapshot_days_count > 0:
                raw_average_inventory = (
                    sum(
                        float(snap["on_hand_quantity"])
                        for snap in daily_by_date.values()
                    )
                    / snapshot_days_count
                )
                average_inventory = round(raw_average_inventory, 2)
            else:
                raw_average_inventory = None
                average_inventory = None

            pair_sales = [
                sale
                for sale in sales_by_pair.get((product_id, warehouse_id), [])
                if pair_window_start <= sale["movement_day"] <= as_of_date
            ]

            has_sales_records = bool(pair_sales)
            raw_units_sold = None
            units_sold = None

            if has_sales_records:
                raw_units_sold = sum(
                    float(sale["daily_sales_quantity"])
                    for sale in pair_sales
                )
                if raw_units_sold <= 0:
                    units_sold = 0
                else:
                    units_sold = (
                        int(raw_units_sold)
                        if raw_units_sold.is_integer()
                        else round(raw_units_sold, 2)
                    )

            period_turnover_ratio = None
            annualized_turnover_ratio = None
            days_inventory_outstanding = None
            insufficient_data_reason = None

            if snapshot_coverage < minimum_snapshot_coverage:
                status = "insufficient_data"
                insufficient_data_reason = "insufficient_snapshot_coverage"
            elif raw_average_inventory is None or raw_average_inventory <= 0:
                status = "insufficient_data"
                insufficient_data_reason = "zero_average_inventory"
            elif not has_sales_records:
                status = "insufficient_data"
                insufficient_data_reason = "missing_sales_data"
            elif raw_units_sold <= 0:
                status = "insufficient_data"
                insufficient_data_reason = "no_sales"
            else:
                raw_period_turnover = (
                    raw_units_sold / raw_average_inventory
                )
                raw_annualized_turnover = (
                    (raw_units_sold * 365.0)
                    / (raw_average_inventory * analysis_period_days)
                )
                raw_dio = (
                    raw_average_inventory / raw_units_sold
                ) * analysis_period_days

                period_turnover_ratio = round(raw_period_turnover, 2)
                annualized_turnover_ratio = round(
                    raw_annualized_turnover, 2
                )
                days_inventory_outstanding = round(raw_dio, 2)

                if (
                    raw_annualized_turnover < low_turnover_threshold
                    and not math.isclose(
                        raw_annualized_turnover,
                        low_turnover_threshold,
                        rel_tol=_BOUNDARY_REL_TOL,
                        abs_tol=_BOUNDARY_ABS_TOL,
                    )
                ):
                    status = "slow_moving"
                elif (
                    raw_annualized_turnover >= high_turnover_threshold
                    or math.isclose(
                        raw_annualized_turnover,
                        high_turnover_threshold,
                        rel_tol=_BOUNDARY_REL_TOL,
                        abs_tol=_BOUNDARY_ABS_TOL,
                    )
                ):
                    status = "fast_moving"
                else:
                    status = "healthy"

            results.append({
                "product_id": product_id,
                "warehouse_id": warehouse_id,
                "as_of_date": as_of_date,
                "analysis_period_days": analysis_period_days,
                "snapshot_days_count": snapshot_days_count,
                "average_inventory": average_inventory,
                "units_sold": units_sold,
                "period_turnover_ratio": period_turnover_ratio,
                "annualized_turnover_ratio": annualized_turnover_ratio,
                "days_inventory_outstanding": days_inventory_outstanding,
                "status": status,
                "insufficient_data_reason": insufficient_data_reason,
            })

        return results
