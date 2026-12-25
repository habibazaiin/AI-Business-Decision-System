
import unittest
from datetime import date
from unittest.mock import MagicMock

from app.agents.inventory.tools.overstock_detection_tools import (
    create_overstock_detection_tool,
)


class TestOverstockDetectionTool(unittest.TestCase):

    def setUp(self):
        self.service = MagicMock()
        self.tool = create_overstock_detection_tool(
            service=self.service
        )

    def test_tool_has_correct_name(self):
        self.assertEqual(
            self.tool.name,
            "overstock_detection_tool",
        )

    def test_successful_execution(self):
        self.service.detect_overstock.return_value = [
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_CAI",
                "as_of_date": date(2026, 12, 13),
                "on_hand_quantity": 250,
                "reserved_quantity": 10,
                "available_quantity": 240,
                "target_stock_level": 200,
                "excess_over_target": 40,
                "average_daily_demand": 1.5,
                "days_of_supply": 160.0,
                "status": "overstock",
                "overstock_reason": "both",
            }
        ]

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 1)
        self.assertEqual(len(result["overstock_results"]), 1)
        self.assertEqual(
            result["overstock_results"][0]["status"],
            "overstock",
        )
        self.assertEqual(
            result["overstock_results"][0]["overstock_reason"],
            "both",
        )

    def test_dates_are_serialized_to_iso_format(self):
        self.service.detect_overstock.return_value = [
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_CAI",
                "as_of_date": date(2026, 12, 13),
                "on_hand_quantity": 100,
                "reserved_quantity": 0,
                "available_quantity": 100,
                "target_stock_level": 120,
                "excess_over_target": 0,
                "average_daily_demand": 2.0,
                "days_of_supply": 50.0,
                "status": "healthy",
                "overstock_reason": None,
            }
        ]

        result = self.tool.invoke({})

        self.assertEqual(
            result["overstock_results"][0]["as_of_date"],
            "2026-12-13",
        )

    def test_empty_results(self):
        self.service.detect_overstock.return_value = []

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 0)
        self.assertEqual(result["overstock_results"], [])

    def test_parameters_are_passed_to_service(self):
        self.service.detect_overstock.return_value = []

        self.tool.invoke({
            "analysis_period_days": 45,
            "max_days_of_supply": 90,
        })

        self.service.detect_overstock.assert_called_once_with(
            analysis_period_days=45,
            max_days_of_supply=90,
        )


if __name__ == "__main__":
    unittest.main()
