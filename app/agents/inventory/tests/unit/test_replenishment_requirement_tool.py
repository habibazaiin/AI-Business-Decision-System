
import unittest
from datetime import date
from unittest.mock import MagicMock

from app.agents.inventory.tools.replenishment_requirement_tools import (
    create_replenishment_requirement_analysis_tool,
)


class TestReplenishmentRequirementTool(unittest.TestCase):

    def setUp(self):
        self.service = MagicMock()
        self.tool = create_replenishment_requirement_analysis_tool(
            service=self.service
        )

    def test_tool_has_correct_name(self):
        self.assertEqual(
            self.tool.name,
            "replenishment_requirement_analysis_tool",
        )

    def test_successful_execution_and_date_serialization(self):
        self.service.analyze_replenishment_requirements.return_value = {
            "record_count": 1,
            "as_of_date": date(2026, 12, 13),
            "analysis_period_days": 30,
            "snapshot_dates_consistent": True,
            "replenishment_results": [
                {
                    "product_id": "PROD_001",
                    "warehouse_id": "WH_CAI",
                    "snapshot_date": date(2026, 12, 13),
                    "analysis_as_of_date": date(2026, 12, 13),
                    "is_stale_snapshot": False,
                    "snapshot_age_days": 0,
                    "replenishment_required": True,
                    "recommended_replenishment_quantity": 100,
                    "quantity_complete": True,
                    "status": "replenishment_required",
                    "insufficient_data_reason": None,
                }
            ],
            "warehouse_replenishment_summary": [],
            "summary": "Replenishment requirement analysis completed.",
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
            result["replenishment_results"][0]["snapshot_date"],
            "2026-12-13",
        )
        self.assertEqual(
            result["replenishment_results"][0]["analysis_as_of_date"],
            "2026-12-13",
        )

    def test_empty_results(self):
        self.service.analyze_replenishment_requirements.return_value = {
            "record_count": 0,
            "as_of_date": None,
            "analysis_period_days": 30,
            "snapshot_dates_consistent": True,
            "replenishment_results": [],
            "warehouse_replenishment_summary": [],
            "summary": "",
            "metrics": {"record_count": 0},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
        }

        result = self.tool.invoke({})
        self.assertEqual(result["record_count"], 0)
        self.assertIsNone(result["as_of_date"])

    def test_parameters_are_passed_to_service(self):
        self.service.analyze_replenishment_requirements.return_value = {
            "record_count": 0,
            "as_of_date": None,
            "analysis_period_days": 45,
            "snapshot_dates_consistent": True,
            "replenishment_results": [],
            "warehouse_replenishment_summary": [],
            "summary": "",
            "metrics": {"record_count": 0},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
        }

        self.tool.invoke({
            "analysis_period_days": 45,
            "fast_moving_daily_demand_threshold": 3.0,
            "slow_moving_daily_demand_threshold": 0.8,
            "preventive_consumption_threshold": 0.75,
            "default_lead_time_days": 6.0,
        })

        self.service.analyze_replenishment_requirements.assert_called_once_with(
            analysis_period_days=45,
            fast_moving_daily_demand_threshold=3.0,
            slow_moving_daily_demand_threshold=0.8,
            preventive_consumption_threshold=0.75,
            default_lead_time_days=6.0,
        )


if __name__ == "__main__":
    unittest.main()
