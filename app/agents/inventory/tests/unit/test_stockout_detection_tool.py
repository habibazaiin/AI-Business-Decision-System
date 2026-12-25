
import unittest
from datetime import date
from unittest.mock import MagicMock

from app.agents.inventory.tools.stockout_detection_tools import (
    create_stockout_detection_tool
)


class TestStockoutDetectionTool(unittest.TestCase):

    def setUp(self):
        self.service = MagicMock()

        self.tool = create_stockout_detection_tool(
            service=self.service
        )

    def test_successful_execution(self):
        self.service.detect_stockouts.return_value = [
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_CAI",
                "as_of_date": date(2026, 12, 13),
                "on_hand_quantity": 10,
                "reserved_quantity": 2,
                "available_quantity": 8,
                "average_daily_demand": 2.0,
                "days_of_inventory_remaining": 4.0,
                "projected_stockout_date": date(2026, 12, 17),
                "status": "at_risk",
                "incoming_quantity": 20
            }
        ]

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 1)
        self.assertEqual(len(result["stockout_results"]), 1)
        self.assertEqual(
            result["stockout_results"][0]["status"],
            "at_risk"
        )

    def test_dates_are_serialized_to_iso_format(self):
        self.service.detect_stockouts.return_value = [
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_CAI",
                "as_of_date": date(2026, 12, 13),
                "on_hand_quantity": 10,
                "reserved_quantity": 2,
                "available_quantity": 8,
                "average_daily_demand": 2.0,
                "days_of_inventory_remaining": 4.0,
                "projected_stockout_date": date(2026, 12, 17),
                "status": "at_risk",
                "incoming_quantity": 20
            }
        ]

        result = self.tool.invoke({})

        row = result["stockout_results"][0]

        self.assertEqual(row["as_of_date"], "2026-12-13")
        self.assertEqual(
            row["projected_stockout_date"],
            "2026-12-17"
        )

    def test_empty_results(self):
        self.service.detect_stockouts.return_value = []

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 0)
        self.assertEqual(result["stockout_results"], [])

    def test_analysis_period_is_passed_to_service(self):
        self.service.detect_stockouts.return_value = []

        self.tool.invoke({
            "analysis_period_days": 15
        })

        self.service.detect_stockouts.assert_called_once_with(
            analysis_period_days=15
        )


if __name__ == "__main__":
    unittest.main()
