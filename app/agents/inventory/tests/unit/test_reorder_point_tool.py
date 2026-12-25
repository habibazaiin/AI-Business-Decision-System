
import unittest
from datetime import date
from unittest.mock import MagicMock

from app.agents.inventory.tools.reorder_point_tools import (
    create_reorder_point_monitoring_tool,
)


class TestReorderPointMonitoringTool(unittest.TestCase):

    def setUp(self):
        self.service = MagicMock()
        self.tool = create_reorder_point_monitoring_tool(
            service=self.service
        )

    def test_tool_has_correct_name(self):
        self.assertEqual(
            self.tool.name,
            "reorder_point_monitoring_tool",
        )

    def test_successful_execution(self):
        self.service.monitor_reorder_points.return_value = [
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_CAI",
                "as_of_date": date(2026, 12, 13),
                "on_hand_quantity": 65,
                "reserved_quantity": 10,
                "available_quantity": 55,
                "incoming_quantity": 0,
                "inventory_position": 55,
                "safety_stock": 20,
                "configured_reorder_level": 50,
                "target_stock_level": 300,
                "average_daily_demand": 3.0,
                "demand_classification": "fast_moving",
                "lead_time_days": 5.0,
                "lead_time_source": "pair_historical_po",
                "calculated_reorder_point": 35.0,
                "preventive_reorder_threshold": 60.0,
                "effective_reorder_point": 60.0,
                "status": "preventive_reorder",
                "insufficient_data_reason": None,
            }
        ]

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 1)
        self.assertEqual(len(result["reorder_results"]), 1)
        self.assertEqual(
            result["reorder_results"][0]["status"],
            "preventive_reorder",
        )

    def test_dates_are_serialized_to_iso_format(self):
        self.service.monitor_reorder_points.return_value = [
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_CAI",
                "as_of_date": date(2026, 12, 13),
                "on_hand_quantity": 100,
                "reserved_quantity": 0,
                "available_quantity": 100,
                "incoming_quantity": 0,
                "inventory_position": 100,
                "safety_stock": 20,
                "configured_reorder_level": 50,
                "target_stock_level": 200,
                "average_daily_demand": 1.5,
                "demand_classification": "medium_moving",
                "lead_time_days": 4.0,
                "lead_time_source": "pair_historical_po",
                "calculated_reorder_point": 26.0,
                "preventive_reorder_threshold": None,
                "effective_reorder_point": 26.0,
                "status": "healthy",
                "insufficient_data_reason": None,
            }
        ]

        result = self.tool.invoke({})

        self.assertEqual(
            result["reorder_results"][0]["as_of_date"],
            "2026-12-13",
        )

    def test_empty_results(self):
        self.service.monitor_reorder_points.return_value = []

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 0)
        self.assertEqual(result["reorder_results"], [])

    def test_parameters_are_passed_to_service(self):
        self.service.monitor_reorder_points.return_value = []

        self.tool.invoke({
            "analysis_period_days": 45,
            "fast_moving_daily_demand_threshold": 3.0,
            "slow_moving_daily_demand_threshold": 0.8,
            "preventive_consumption_threshold": 0.75,
            "near_reorder_buffer_pct": 0.2,
            "default_lead_time_days": 7.0,
        })

        self.service.monitor_reorder_points.assert_called_once_with(
            analysis_period_days=45,
            fast_moving_daily_demand_threshold=3.0,
            slow_moving_daily_demand_threshold=0.8,
            preventive_consumption_threshold=0.75,
            near_reorder_buffer_pct=0.2,
            default_lead_time_days=7.0,
        )


if __name__ == "__main__":
    unittest.main()
