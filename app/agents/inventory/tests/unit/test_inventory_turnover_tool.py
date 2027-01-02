
import unittest
from datetime import date
from unittest.mock import MagicMock

from app.agents.inventory.tools.inventory_turnover_tools import (
    create_inventory_turnover_analysis_tool,
)


class TestInventoryTurnoverTool(unittest.TestCase):

    def setUp(self):
        self.service = MagicMock()
        self.tool = create_inventory_turnover_analysis_tool(
            service=self.service
        )

    def test_tool_has_correct_name(self):
        self.assertEqual(
            self.tool.name,
            "inventory_turnover_analysis_tool",
        )

    def test_successful_execution(self):
        self.service.analyze_turnover.return_value = [
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_CAI",
                "as_of_date": date(2026, 12, 13),
                "analysis_period_days": 30,
                "snapshot_days_count": 30,
                "average_inventory": 100.0,
                "units_sold": 60,
                "period_turnover_ratio": 0.6,
                "annualized_turnover_ratio": 7.3,
                "days_inventory_outstanding": 50.0,
                "status": "healthy",
                "insufficient_data_reason": None,
            }
        ]

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 1)
        self.assertEqual(len(result["turnover_results"]), 1)
        self.assertEqual(
            result["turnover_results"][0]["status"],
            "healthy",
        )
        self.assertIsNone(
            result["turnover_results"][0]["insufficient_data_reason"]
        )

    def test_dates_are_serialized_to_iso_format(self):
        self.service.analyze_turnover.return_value = [
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_CAI",
                "as_of_date": date(2026, 12, 13),
                "analysis_period_days": 30,
                "snapshot_days_count": 30,
                "average_inventory": 100.0,
                "units_sold": None,
                "period_turnover_ratio": None,
                "annualized_turnover_ratio": None,
                "days_inventory_outstanding": None,
                "status": "insufficient_data",
                "insufficient_data_reason": "missing_sales_data",
            }
        ]

        result = self.tool.invoke({})

        self.assertEqual(
            result["turnover_results"][0]["as_of_date"],
            "2026-12-13",
        )

    def test_empty_results(self):
        self.service.analyze_turnover.return_value = []

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 0)
        self.assertEqual(result["turnover_results"], [])

    def test_parameters_are_passed_to_service(self):
        self.service.analyze_turnover.return_value = []

        self.tool.invoke({
            "analysis_period_days": 60,
            "low_turnover_threshold": 3.0,
            "high_turnover_threshold": 10.0,
            "minimum_snapshot_coverage": 0.75,
        })

        self.service.analyze_turnover.assert_called_once_with(
            analysis_period_days=60,
            low_turnover_threshold=3.0,
            high_turnover_threshold=10.0,
            minimum_snapshot_coverage=0.75,
        )


if __name__ == "__main__":
    unittest.main()
