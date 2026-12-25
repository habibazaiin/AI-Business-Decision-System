
import unittest
from datetime import timedelta

from app.agents.inventory.repositories.stockout_detection_repository import (
    StockoutDetectionRepository,
)


class TestStockoutDetectionRepository(unittest.TestCase):

    def setUp(self):
        self.repository = StockoutDetectionRepository()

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

    def test_get_sales_history(self):
        snapshots = self.repository.get_latest_snapshots()

        as_of_date = max(
            row["snapshot_date"] for row in snapshots
        )

        start_date = as_of_date - timedelta(days=30)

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

        as_of_date = max(
            row["snapshot_date"] for row in snapshots
        )

        shipments = self.repository.get_open_incoming_shipments(
            as_of_date=as_of_date
        )

        self.assertIsInstance(shipments, list)

        for shipment in shipments:
            remaining_quantity = (
                shipment["ordered_quantity"]
                - shipment["received_quantity"]
            )

            self.assertGreater(remaining_quantity, 0)
            self.assertGreaterEqual(
                shipment["expected_arrival_date"],
                as_of_date,
            )


if __name__ == "__main__":
    unittest.main()
