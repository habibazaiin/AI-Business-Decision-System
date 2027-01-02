
import unittest
from datetime import date
from unittest.mock import MagicMock

from app.agents.inventory.tools.inventory_risk_tools import (
    create_inventory_risk_assessment_tool,
)


class TestInventoryRiskAssessmentTool(unittest.TestCase):

    def setUp(self):
        self.service = MagicMock()
        self.tool = create_inventory_risk_assessment_tool(
            service=self.service
        )

    def test_tool_has_correct_name(self):
        self.assertEqual(
            self.tool.name,
            "inventory_risk_assessment_tool",
        )

    def test_successful_execution_and_date_serialization(self):
        self.service.assess_risks.return_value = {
            "record_count": 1,
            "risk_assessment_period_days": 30,
            "risk_results": [
                {
                    "product_id": "PROD_008",
                    "warehouse_id": "WH_ALX",
                    "as_of_date": date(2026, 12, 13),
                    "available_quantity": 241,
                    "stockout_risk_score": 0,
                    "overstock_risk_score": 90,
                    "demand_uncertainty_score": 35,
                    "supplier_dependency_score": 0,
                    "warehouse_capacity_score": 0,
                    "weighted_risk_score": 30.83,
                    "overall_risk_score": 75.0,
                    "critical_dimension_detected": True,
                    "critical_floor_applied": True,
                    "status": "critical",
                    "primary_risk_driver": "overstock_risk",
                    "data_confidence": 1.0,
                    "confidence_level": "high",
                    "missing_dimensions": [],
                    "risk_factors": {},
                }
            ],
            "warehouse_capacity_summary": [
                {
                    "warehouse_id": "WH_ALX",
                    "warehouse_name": "Alexandria North Hub",
                    "used_volume_m3": 62.71,
                    "storage_capacity_m3": 2900.0,
                    "utilization_pct": 2.16,
                    "warehouse_capacity_score": 0,
                    "status": "low",
                    "scope": "warehouse_level",
                }
            ],
            "summary": "Inventory risk assessment completed successfully.",
            "metrics": {"record_count": 1, "critical_count": 1},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
        }

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 1)
        self.assertEqual(
            result["risk_results"][0]["as_of_date"],
            "2026-12-13",
        )
        self.assertEqual(
            result["risk_results"][0]["status"],
            "critical",
        )
        self.assertNotIn("risk_level", result["risk_results"][0])
        self.assertEqual(len(result["warehouse_capacity_summary"]), 1)

    def test_empty_results(self):
        self.service.assess_risks.return_value = {
            "record_count": 0,
            "risk_assessment_period_days": 30,
            "risk_results": [],
            "warehouse_capacity_summary": [],
            "summary": "No records.",
            "metrics": {"record_count": 0},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
        }

        result = self.tool.invoke({})

        self.assertEqual(result["record_count"], 0)
        self.assertEqual(result["risk_results"], [])

    def test_parameters_are_passed_to_service(self):
        self.service.assess_risks.return_value = {
            "record_count": 0,
            "risk_assessment_period_days": 45,
            "risk_results": [],
            "warehouse_capacity_summary": [],
            "summary": "",
            "metrics": {"record_count": 0},
            "findings": [],
            "risks": [],
            "recommendations": [],
            "assumptions": [],
        }

        self.tool.invoke({
            "analysis_period_days": 45,
            "max_days_of_supply": 90,
            "minimum_confidence": 0.6,
            "minimum_snapshot_coverage": 0.75,
            "minimum_po_observations": 3,
        })

        self.service.assess_risks.assert_called_once_with(
            analysis_period_days=45,
            max_days_of_supply=90,
            minimum_confidence=0.6,
            minimum_snapshot_coverage=0.75,
            minimum_po_observations=3,
        )


if __name__ == "__main__":
    unittest.main()
