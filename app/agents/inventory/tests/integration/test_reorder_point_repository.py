
import unittest
from datetime import timedelta

from app.agents.inventory.repositories.reorder_point_repository import (
    ReorderPointRepository,
)


class TestReorderPointRepository(unittest.TestCase):

    def setUp(self):
        self.repository = ReorderPointRepository()

    def test_get_latest_snapshots(self):
        snapshots = self.repository.get_latest_snapshots()

        self.assertIsInstance(snapshots, list)
        self.assertGreater(len(snapshots), 0)

        required_fields = {
            "product_id",
            "warehouse_id",
            "snapshot_date",
            "on_hand_quantity",
            "reserved_quantity",
        }
        self.assertTrue(required_fields.issubset(snapshots[0].keys()))

    def test_get_replenishment_policies(self):
        policies = self.repository.get_replenishment_policies()

        self.assertIsInstance(policies, list)
        self.assertGreater(len(policies), 0)

        required_fields = {
            "policy_id",
            "product_id",
            "warehouse_id",
            "safety_stock",
            "reorder_level",
            "target_stock_level",
            "updated_at",
        }
        self.assertTrue(required_fields.issubset(policies[0].keys()))

        pairs = [
            (row["product_id"], row["warehouse_id"])
            for row in policies
        ]
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_get_sales_history(self):
        snapshots = self.repository.get_latest_snapshots()
        as_of_date = max(row["snapshot_date"] for row in snapshots)
        start_date = as_of_date - timedelta(days=29)

        sales = self.repository.get_sales_history(
            start_date=start_date,
            end_date=as_of_date,
        )

        self.assertIsInstance(sales, list)
        for row in sales:
            self.assertGreater(row["daily_sales_quantity"], 0)
            self.assertGreaterEqual(row["movement_day"], start_date)
            self.assertLessEqual(row["movement_day"], as_of_date)

    def test_get_open_incoming_shipments(self):
        snapshots = self.repository.get_latest_snapshots()
        as_of_date = max(row["snapshot_date"] for row in snapshots)

        shipments = self.repository.get_open_incoming_shipments(
            as_of_date=as_of_date
        )

        self.assertIsInstance(shipments, list)
        for shipment in shipments:
            remaining = (
                shipment["ordered_quantity"] - shipment["received_quantity"]
            )
            self.assertGreater(remaining, 0)
            self.assertGreaterEqual(
                shipment["expected_arrival_date"],
                as_of_date,
            )

    def test_get_historical_lead_times(self):
        lead_times = self.repository.get_historical_lead_times()

        self.assertIsInstance(lead_times, list)
        self.assertGreater(len(lead_times), 0)

        required_fields = {
            "product_id",
            "warehouse_id",
            "avg_lead_time_days",
            "po_count",
        }
        self.assertTrue(required_fields.issubset(lead_times[0].keys()))

        pairs = []
        for row in lead_times:
            self.assertGreaterEqual(row["avg_lead_time_days"], 0)
            self.assertGreater(row["po_count"], 0)
            pairs.append((row["product_id"], row["warehouse_id"]))

        self.assertEqual(len(pairs), len(set(pairs)))


if __name__ == "__main__":
    unittest.main()
