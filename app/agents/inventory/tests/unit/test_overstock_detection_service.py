
import unittest
from datetime import date
from decimal import Decimal
from unittest.mock import Mock

from app.agents.inventory.services.overstock_detection_service import (
    OverstockDetectionService,
)


class TestOverstockDetectionService(unittest.TestCase):

    def setUp(self):
        self.as_of_date = date(2026, 12, 13)
        self.repository = Mock()

        self.repository.get_latest_snapshots.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "snapshot_date": self.as_of_date,
            "on_hand_quantity": 100,
            "reserved_quantity": 20,
        }]

        self.repository.get_replenishment_policies.return_value = [{
            "policy_id": 1,
            "product_id": "P001",
            "warehouse_id": "WH001",
            "safety_stock": 10,
            "reorder_level": 30,
            "target_stock_level": 100,
        }]

        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": Decimal("60"),
        }]

        self.service = OverstockDetectionService(self.repository)

    def test_healthy_with_both_policy_and_demand(self):
        result = self.service.detect_overstock()[0]

        self.assertEqual(result["available_quantity"], 80)
        self.assertEqual(result["target_stock_level"], 100)
        self.assertEqual(result["excess_over_target"], 0)
        self.assertEqual(result["average_daily_demand"], 2.0)
        self.assertEqual(result["days_of_supply"], 40.0)
        self.assertEqual(result["status"], "healthy")
        self.assertIsNone(result["overstock_reason"])

    def test_overstock_exceeds_target_stock_only(self):
        self.repository.get_latest_snapshots.return_value[0][
            "on_hand_quantity"
        ] = 140
        self.repository.get_latest_snapshots.return_value[0][
            "reserved_quantity"
        ] = 20

        result = self.service.detect_overstock()[0]

        self.assertEqual(result["available_quantity"], 120)
        self.assertEqual(result["excess_over_target"], 20)
        self.assertEqual(result["days_of_supply"], 60.0)
        self.assertEqual(result["status"], "overstock")
        self.assertEqual(
            result["overstock_reason"],
            "exceeds_target_stock",
        )

    def test_overstock_exceeds_days_of_supply_only(self):
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": Decimal("15"),
        }]

        result = self.service.detect_overstock()[0]

        self.assertEqual(result["available_quantity"], 80)
        self.assertEqual(result["excess_over_target"], 0)
        self.assertEqual(result["average_daily_demand"], 0.5)
        self.assertEqual(result["days_of_supply"], 160.0)
        self.assertEqual(result["status"], "overstock")
        self.assertEqual(
            result["overstock_reason"],
            "exceeds_days_of_supply",
        )

    def test_overstock_exceeds_both_conditions(self):
        self.repository.get_latest_snapshots.return_value[0][
            "on_hand_quantity"
        ] = 200
        self.repository.get_latest_snapshots.return_value[0][
            "reserved_quantity"
        ] = 0
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": Decimal("30"),
        }]

        result = self.service.detect_overstock()[0]

        self.assertEqual(result["excess_over_target"], 100)
        self.assertEqual(result["days_of_supply"], 200.0)
        self.assertEqual(result["status"], "overstock")
        self.assertEqual(result["overstock_reason"], "both")

    def test_no_policy_but_sales_available_healthy(self):
        self.repository.get_replenishment_policies.return_value = []

        result = self.service.detect_overstock()[0]

        self.assertIsNone(result["target_stock_level"])
        self.assertIsNone(result["excess_over_target"])
        self.assertEqual(result["days_of_supply"], 40.0)
        self.assertEqual(result["status"], "healthy")
        self.assertIsNone(result["overstock_reason"])

    def test_no_policy_but_sales_available_overstock(self):
        self.repository.get_replenishment_policies.return_value = []
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": Decimal("15"),
        }]

        result = self.service.detect_overstock()[0]

        self.assertIsNone(result["target_stock_level"])
        self.assertIsNone(result["excess_over_target"])
        self.assertEqual(result["days_of_supply"], 160.0)
        self.assertEqual(result["status"], "overstock")
        self.assertEqual(
            result["overstock_reason"],
            "exceeds_days_of_supply",
        )

    def test_policy_available_but_no_sales_healthy(self):
        self.repository.get_sales_history.return_value = []

        result = self.service.detect_overstock()[0]

        self.assertEqual(result["target_stock_level"], 100)
        self.assertEqual(result["excess_over_target"], 0)
        self.assertIsNone(result["average_daily_demand"])
        self.assertIsNone(result["days_of_supply"])
        self.assertEqual(result["status"], "healthy")
        self.assertIsNone(result["overstock_reason"])

    def test_policy_available_but_no_sales_overstock(self):
        self.repository.get_sales_history.return_value = []
        self.repository.get_replenishment_policies.return_value[0][
            "target_stock_level"
        ] = 0

        result = self.service.detect_overstock()[0]

        self.assertEqual(result["target_stock_level"], 0)
        self.assertEqual(result["excess_over_target"], 80)
        self.assertIsNone(result["average_daily_demand"])
        self.assertIsNone(result["days_of_supply"])
        self.assertEqual(result["status"], "overstock")
        self.assertEqual(
            result["overstock_reason"],
            "exceeds_target_stock",
        )

    def test_insufficient_data_when_both_policy_and_sales_missing(self):
        self.repository.get_replenishment_policies.return_value = []
        self.repository.get_sales_history.return_value = []

        result = self.service.detect_overstock()[0]

        self.assertIsNone(result["target_stock_level"])
        self.assertIsNone(result["excess_over_target"])
        self.assertIsNone(result["average_daily_demand"])
        self.assertIsNone(result["days_of_supply"])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertIsNone(result["overstock_reason"])

    def test_zero_sales_without_policy_is_insufficient_data(self):
        self.repository.get_replenishment_policies.return_value = []
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": 0,
        }]

        result = self.service.detect_overstock()[0]

        self.assertEqual(result["average_daily_demand"], 0)
        self.assertIsNone(result["days_of_supply"])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertIsNone(result["overstock_reason"])

    def test_zero_or_negative_available_is_never_overstock(self):
        self.repository.get_latest_snapshots.return_value[0][
            "on_hand_quantity"
        ] = 10
        self.repository.get_latest_snapshots.return_value[0][
            "reserved_quantity"
        ] = 10
        self.repository.get_replenishment_policies.return_value = []
        self.repository.get_sales_history.return_value = []

        result = self.service.detect_overstock()[0]

        self.assertEqual(result["available_quantity"], 0)
        self.assertEqual(result["status"], "healthy")
        self.assertIsNone(result["overstock_reason"])

    def test_empty_snapshots_returns_empty_list(self):
        self.repository.get_latest_snapshots.return_value = []

        result = self.service.detect_overstock()

        self.assertEqual(result, [])

    def test_invalid_parameters_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.service.detect_overstock(analysis_period_days=0)

        with self.assertRaises(ValueError):
            self.service.detect_overstock(max_days_of_supply=0)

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

        self.repository.get_replenishment_policies.return_value = []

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

        results = self.service.detect_overstock()

        p001 = next(item for item in results if item["product_id"] == "P001")
        p002 = next(item for item in results if item["product_id"] == "P002")

        self.assertEqual(p001["average_daily_demand"], 1.0)
        self.assertEqual(p001["days_of_supply"], 100.0)
        self.assertEqual(p002["average_daily_demand"], 1.0)
        self.assertEqual(p002["days_of_supply"], 100.0)


if __name__ == "__main__":
    unittest.main()
