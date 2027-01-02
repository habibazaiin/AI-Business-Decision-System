
import unittest
from datetime import timedelta

from app.agents.inventory.repositories.overstock_detection_repository import (
    OverstockDetectionRepository,
)


class TestOverstockDetectionRepository(unittest.TestCase):

    def setUp(self):
        self.repository = OverstockDetectionRepository()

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

        as_of_date = max(
            row["snapshot_date"] for row in snapshots
        )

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


if __name__ == "__main__":
    unittest.main()
