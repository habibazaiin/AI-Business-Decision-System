
import unittest
from datetime import date
from unittest.mock import MagicMock

from app.agents.inventory.tools.warehouse_capacity_tools import (
    create_warehouse_capacity_analysis_tool,
)


class TestWarehouseCapacityAnalysisTool(unittest.TestCase):

    def setUp(self):
        self.service = MagicMock()
        self.tool = create_warehouse_capacity_analysis_tool(
            service=self.service
        )

    def test_tool_has_correct_name(self):
        self.assertEqual(
            self.tool.name,
            "warehouse_capacity_analysis_tool",
        )

    def test_successful_execution_and_date_serialization(self):
        self.service.analyze_capacity.return_value = {
            "record_count": 1,
            "as_of_date": date(2026, 12, 13),
            "snapshot_dates_consistent": True,
            "warehouse_results": [
                {
                    "warehouse_id": "WH_CAI",
                    "warehouse_name": "Cairo Central",
                    "region": "Cairo",
                    "as_of_date": date(2026, 12, 13),
                    "storage_capacity_m3": 4500.0,
                    "stocked_sku_count": 40,
                    "total_on_hand_units": 5559,
                    "total_reserved_units": 100,
                    "used_volume_m3": 51.01,
                    "reserved_volume_m3": 1.2,
                    "available_capacity_m3": 4448.99,
                    "overflow_volume_m3": 0.0,
                    "current_utilization_pct": 1.13,
                    "status": "underutilized",
                    "incoming_units": 50,
                    "incoming_volume_m3": 0.99,
                    "projected_used_volume_m3": 52.0,
                    "projected_available_capacity_m3": 4448.0,
                    "projected_overflow_volume_m3": 0.0,
                    "projected_utilization_pct": 1.16,
                    "projected_status": "underutilized",
                    "incoming_breach_risk": False,
                    "current_data_complete": True,
                    "incoming_volume_complete": True,
                    "projected_data_complete": True,
                    "insufficient_data_reason": None,
                    "top_space_consumers": [],
                    "category_volume_breakdown": {},
                }
            ],
            "summary": "Warehouse capacity analysis completed successfully.",
            "metrics": {"record_count": 1},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
        }

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 1)
        self.assertEqual(result["as_of_date"], "2026-12-13")
        self.assertEqual(
            result["warehouse_results"][0]["as_of_date"],
            "2026-12-13",
        )
        self.assertEqual(
            result["warehouse_results"][0]["status"],
            "underutilized",
        )

    def test_empty_results(self):
        self.service.analyze_capacity.return_value = {
            "record_count": 0,
            "as_of_date": None,
            "snapshot_dates_consistent": True,
            "warehouse_results": [],
            "summary": "No warehouses.",
            "metrics": {"record_count": 0},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
        }

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 0)
        self.assertIsNone(result["as_of_date"])
        self.assertEqual(result["warehouse_results"], [])

    def test_parameters_are_passed_to_service(self):
        self.service.analyze_capacity.return_value = {
            "record_count": 0,
            "as_of_date": None,
            "snapshot_dates_consistent": True,
            "warehouse_results": [],
            "summary": "",
            "metrics": {"record_count": 0},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
        }

        self.tool.invoke({
            "warning_utilization_pct": 70.0,
            "high_utilization_pct": 80.0,
            "critical_utilization_pct": 90.0,
            "underutilized_threshold_pct": 15.0,
            "top_space_consumers_limit": 3,
        })

        self.service.analyze_capacity.assert_called_once_with(
            warning_utilization_pct=70.0,
            high_utilization_pct=80.0,
            critical_utilization_pct=90.0,
            underutilized_threshold_pct=15.0,
            top_space_consumers_limit=3,
        )


if __name__ == "__main__":
    unittest.main()
