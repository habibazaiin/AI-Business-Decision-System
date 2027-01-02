
from datetime import timedelta


class StockoutDetectionService:

    def __init__(self, repository):
        self.repository = repository

    def detect_stockouts(
        self,
        analysis_period_days: int = 30,
    ) -> list[dict]:

        if analysis_period_days <= 0:
            raise ValueError("analysis_period_days must be positive")

        snapshots = self.repository.get_latest_snapshots()

        if not snapshots:
            return []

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

        results = []

        for snapshot in snapshots:
            product_id = snapshot["product_id"]
            warehouse_id = snapshot["warehouse_id"]
            as_of_date = snapshot["snapshot_date"]

            on_hand = snapshot["on_hand_quantity"]
            reserved = snapshot["reserved_quantity"]

            available = on_hand - reserved

            row_sales_start = as_of_date - timedelta(
                days=analysis_period_days - 1
            )

            pair_sales = [
                sale for sale in sales
                if sale["product_id"] == product_id
                and sale["warehouse_id"] == warehouse_id
                and row_sales_start <= sale["movement_day"] <= as_of_date
            ]

            if available <= 0:
                results.append({
                    "product_id": product_id,
                    "warehouse_id": warehouse_id,
                    "as_of_date": as_of_date,
                    "on_hand_quantity": on_hand,
                    "reserved_quantity": reserved,
                    "available_quantity": available,
                    "average_daily_demand": None,
                    "days_of_inventory_remaining": 0,
                    "projected_stockout_date": as_of_date,
                    "status": "out_of_stock",
                    "incoming_quantity": 0,
                })
                continue

            if not pair_sales:
                results.append({
                    "product_id": product_id,
                    "warehouse_id": warehouse_id,
                    "as_of_date": as_of_date,
                    "on_hand_quantity": on_hand,
                    "reserved_quantity": reserved,
                    "available_quantity": available,
                    "average_daily_demand": None,
                    "days_of_inventory_remaining": None,
                    "projected_stockout_date": None,
                    "status": "insufficient_data",
                    "incoming_quantity": 0,
                })
                continue

            total_sales = sum(
                sale["daily_sales_quantity"]
                for sale in pair_sales
            )

            # Handle zero or negative sales safely.
            if total_sales <= 0:
                results.append({
                    "product_id": product_id,
                    "warehouse_id": warehouse_id,
                    "as_of_date": as_of_date,
                    "on_hand_quantity": on_hand,
                    "reserved_quantity": reserved,
                    "available_quantity": available,
                    "average_daily_demand": 0,
                    "days_of_inventory_remaining": None,
                    "projected_stockout_date": None,
                    "status": "insufficient_data",
                    "incoming_quantity": 0,
                })
                continue

            average_daily_demand = (
                total_sales / analysis_period_days
            )

            days_remaining = (
                available / average_daily_demand
            )

            pair_shipments = [
                shipment for shipment in shipments
                if shipment["product_id"] == product_id
                and shipment["warehouse_id"] == warehouse_id
                and shipment["expected_arrival_date"] > as_of_date
            ]

            incoming_quantity = sum(
                shipment["ordered_quantity"]
                - shipment["received_quantity"]
                for shipment in pair_shipments
            )

            projected_stock = float(available)
            projected_stockout_date = None

            shipments_by_date = {}

            for shipment in pair_shipments:
                arrival_date = shipment["expected_arrival_date"]

                shipments_by_date.setdefault(
                    arrival_date, 0
                )

                shipments_by_date[arrival_date] += (
                    shipment["ordered_quantity"]
                    - shipment["received_quantity"]
                )

            for day in range(1, analysis_period_days + 1):
                current_date = as_of_date + timedelta(days=day)

                # Demand is consumed before shipment arrival.
                if projected_stock <= average_daily_demand:
                    projected_stockout_date = current_date
                    break

                projected_stock -= average_daily_demand

                # Add shipments on their expected arrival dates.
                projected_stock += shipments_by_date.get(
                    current_date, 0
                )

            status = (
                "at_risk"
                if projected_stockout_date
                else "healthy"
            )

            results.append({
                "product_id": product_id,
                "warehouse_id": warehouse_id,
                "as_of_date": as_of_date,
                "on_hand_quantity": on_hand,
                "reserved_quantity": reserved,
                "available_quantity": available,
                "average_daily_demand": round(
                    average_daily_demand, 2
                ),
                "days_of_inventory_remaining": round(
                    days_remaining, 2
                ),
                "projected_stockout_date": projected_stockout_date,
                "status": status,
                "incoming_quantity": incoming_quantity,
            })

        return results
