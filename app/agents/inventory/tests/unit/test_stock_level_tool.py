
import unittest
from unittest.mock import Mock
from datetime import date

from app.agents.inventory.tools.stock_level_tools import (
    create_stock_level_monitoring_tool
)


class TestStockLevelMonitoringTool(unittest.TestCase):

    def setUp(self):
        self.mock_service = Mock()

        self.tool = create_stock_level_monitoring_tool(
            service=self.mock_service
        )

    def test_tool_returns_stock_levels(self):
        self.mock_service.get_stock_levels.return_value = [
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_CAI",
                "snapshot_date": date(2026, 12, 21),
                "on_hand_quantity": 100,
                "reserved_quantity": 20,
                "available_quantity": 80
            }
        ]

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 1)
        self.assertEqual(len(result["stock_levels"]), 1)
        self.assertEqual(
            result["stock_levels"][0]["available_quantity"],
            80
        )

    def test_snapshot_date_is_converted_to_string(self):
        self.mock_service.get_stock_levels.return_value = [
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_CAI",
                "snapshot_date": date(2026, 12, 21),
                "on_hand_quantity": 100,
                "reserved_quantity": 20,
                "available_quantity": 80
            }
        ]

        result = self.tool.invoke({})

        self.assertEqual(
            result["stock_levels"][0]["snapshot_date"],
            "2026-12-21"
        )

    def test_tool_handles_empty_data(self):
        self.mock_service.get_stock_levels.return_value = []

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 0)
        self.assertEqual(result["stock_levels"], [])

    def test_service_is_called_once(self):
        self.mock_service.get_stock_levels.return_value = []

        self.tool.invoke({})

        self.mock_service.get_stock_levels.assert_called_once()

    def test_tool_has_correct_name(self):
        self.assertEqual(
            self.tool.name,
            "stock_level_monitoring_tool"
        )


if __name__ == "__main__":
    unittest.main()
