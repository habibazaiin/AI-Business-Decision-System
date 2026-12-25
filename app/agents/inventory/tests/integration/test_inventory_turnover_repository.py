
import unittest
from datetime import timedelta

from app.agents.inventory.repositories.inventory_turnover_repository import (
    InventoryTurnoverRepository,
)


class TestInventoryTurnoverRepository(unittest.TestCase):

    def setUp(self):
        self.repository = InventoryTurnoverRepository()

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

    def test_get_daily_snapshots(self):
        latest = self.repository.get_latest_snapshots()
        as_of_date = max(row["snapshot_date"] for row in latest)
        start_date = as_of_date - timedelta(days=29)

        daily_snapshots = self.repository.get_daily_snapshots(
            start_date=start_date,
            end_date=as_of_date,
        )

        self.assertIsInstance(daily_snapshots, list)
        self.assertGreater(len(daily_snapshots), 0)

        required_fields = {
            "snapshot_id",
            "product_id",
            "warehouse_id",
            "snapshot_date",
            "on_hand_quantity",
            "reserved_quantity",
        }

        self.assertTrue(
            required_fields.issubset(daily_snapshots[0].keys())
        )

        seen_keys = set()
        for row in daily_snapshots:
            self.assertGreaterEqual(row["snapshot_date"], start_date)
            self.assertLessEqual(row["snapshot_date"], as_of_date)

            key = (
                row["product_id"],
                row["warehouse_id"],
                row["snapshot_date"],
            )
            self.assertNotIn(key, seen_keys)
            seen_keys.add(key)

    def test_get_sales_history(self):
        latest = self.repository.get_latest_snapshots()
        as_of_date = max(row["snapshot_date"] for row in latest)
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
