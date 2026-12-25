
import unittest
from datetime import date, timedelta
from unittest.mock import Mock

from app.agents.inventory.services.stockout_detection_service import (
    StockoutDetectionService,
)


class TestStockoutDetectionService(unittest.TestCase):

    def setUp(self):
        self.as_of_date = date(2026, 12, 13)

        self.repository = Mock()

        self.repository.get_latest_snapshots.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "snapshot_date": self.as_of_date,
            "on_hand_quantity": 100,
            "reserved_quantity": 10,
        }]

        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": 30,
        }]

        self.repository.get_open_incoming_shipments.return_value = []

        self.service = StockoutDetectionService(self.repository)

    def test_current_stockout(self):
        self.repository.get_latest_snapshots.return_value[0][
            "on_hand_quantity"
        ] = 10

        self.repository.get_latest_snapshots.return_value[0][
            "reserved_quantity"
        ] = 10

        result = self.service.detect_stockouts()[0]

        self.assertEqual(result["status"], "out_of_stock")
        self.assertEqual(result["available_quantity"], 0)

    def test_insufficient_sales_data(self):
        self.repository.get_sales_history.return_value = []

        result = self.service.detect_stockouts()[0]

        self.assertEqual(result["status"], "insufficient_data")
        self.assertIsNone(result["average_daily_demand"])

    def test_stockout_risk_without_incoming_shipments(self):
        result = self.service.detect_stockouts()[0]

        self.assertEqual(result["status"], "healthy")
        self.assertEqual(result["average_daily_demand"], 1)

        self.repository.get_latest_snapshots.return_value[0][
            "on_hand_quantity"
        ] = 20

        result = self.service.detect_stockouts()[0]

        self.assertEqual(result["status"], "at_risk")
        self.assertIsNotNone(result["projected_stockout_date"])

    def test_incoming_shipment_before_stockout(self):
        self.repository.get_latest_snapshots.return_value[0][
            "on_hand_quantity"
        ] = 20

        self.repository.get_open_incoming_shipments.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "expected_arrival_date": (
                self.as_of_date + timedelta(days=5)
            ),
            "ordered_quantity": 100,
            "received_quantity": 0,
        }]

        result = self.service.detect_stockouts()[0]

        self.assertEqual(result["status"], "healthy")
        self.assertEqual(result["incoming_quantity"], 100)
        self.assertIsNone(result["projected_stockout_date"])

    def test_invalid_analysis_period(self):
        with self.assertRaises(ValueError):
            self.service.detect_stockouts(analysis_period_days=0)

    def test_sales_history_uses_individual_snapshot_date_window(self):
        self.repository.get_latest_snapshots.return_value = [
            {
                "product_id": "P001",
                "warehouse_id": "WH001",
                "snapshot_date": date(2026, 12, 13),
                "on_hand_quantity": 100,
                "reserved_quantity": 0,
            },
            {
                "product_id": "P002",
                "warehouse_id": "WH001",
                "snapshot_date": date(2026, 12, 10),
                "on_hand_quantity": 100,
                "reserved_quantity": 0,
            },
        ]

        self.repository.get_sales_history.return_value = [
            {
                "product_id": "P001",
                "warehouse_id": "WH001",
                "movement_day": date(2026, 11, 12),
                "daily_sales_quantity": 60,
            },
            {
                "product_id": "P001",
                "warehouse_id": "WH001",
                "movement_day": date(2026, 12, 13),
                "daily_sales_quantity": 30,
            },
            {
                "product_id": "P002",
                "warehouse_id": "WH001",
                "movement_day": date(2026, 12, 10),
                "daily_sales_quantity": 30,
            },
        ]

        results = self.service.detect_stockouts()

        p001_result = next(
            item for item in results
            if item["product_id"] == "P001"
        )

        p002_result = next(
            item for item in results
            if item["product_id"] == "P002"
        )

        self.assertEqual(p001_result["average_daily_demand"], 1)
        self.assertEqual(p002_result["average_daily_demand"], 1)

    def test_zero_sales_quantity(self):
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": 0,
        }]

        result = self.service.detect_stockouts()[0]

        self.assertEqual(result["average_daily_demand"], 0)
        self.assertIsNone(result["days_of_inventory_remaining"])
        self.assertEqual(result["status"], "insufficient_data")


if __name__ == "__main__":
    unittest.main()
