
import unittest
from datetime import date

from app.agents.inventory.tools.inventory_risk_tools import (
    create_inventory_risk_assessment_tool,
)


class TestInventoryRiskAssessmentToolIntegration(unittest.TestCase):

    def setUp(self):
        self.tool = create_inventory_risk_assessment_tool()

    def test_inventory_risk_tool_with_database(self):
        result = self.tool.invoke({
            "analysis_period_days": 30,
        })

        self.assertIsInstance(result, dict)
        self.assertIn("record_count", result)
        self.assertIn("risk_assessment_period_days", result)
        self.assertIn("risk_results", result)
        self.assertIn("warehouse_capacity_summary", result)
        self.assertIn("metrics", result)
        self.assertIn("findings", result)
        self.assertIn("risks", result)
        self.assertIn("recommendations", result)
        self.assertIn("assumptions", result)

        rows = result["risk_results"]
        self.assertIsInstance(rows, list)
        self.assertGreater(result["record_count"], 0)
        self.assertEqual(result["record_count"], len(rows))

        warehouses = result["warehouse_capacity_summary"]
        self.assertIsInstance(warehouses, list)
        self.assertGreater(len(warehouses), 0)

        for wh in warehouses:
            self.assertEqual(wh["scope"], "warehouse_level")
            self.assertIn("warehouse_id", wh)
            self.assertIn("warehouse_name", wh)
            self.assertIn("used_volume_m3", wh)
            self.assertIn("storage_capacity_m3", wh)
            self.assertIn("utilization_pct", wh)
            self.assertIn("warehouse_capacity_score", wh)
            self.assertIn(
                wh["status"],
                {"critical", "high", "medium", "low", "insufficient_data"},
            )

        required_fields = {
            "product_id",
            "warehouse_id",
            "as_of_date",
            "available_quantity",
            "stockout_risk_score",
            "overstock_risk_score",
            "demand_uncertainty_score",
            "supplier_dependency_score",
            "warehouse_capacity_score",
            "weighted_risk_score",
            "overall_risk_score",
            "critical_dimension_detected",
            "critical_floor_applied",
            "status",
            "primary_risk_driver",
            "data_confidence",
            "confidence_level",
            "missing_dimensions",
            "risk_factors",
        }

        valid_statuses = {
            "critical",
            "high",
            "medium",
            "low",
            "insufficient_data",
        }
        valid_drivers = {
            "stockout_risk",
            "overstock_risk",
            "demand_uncertainty",
            "supplier_dependency",
            None,
        }

        for row in rows:
            self.assertTrue(required_fields.issubset(row.keys()))
            self.assertNotIn("risk_level", row)

            self.assertIsInstance(row["as_of_date"], str)
            date.fromisoformat(row["as_of_date"])

            self.assertIn(row["status"], valid_statuses)
            self.assertIn(row["primary_risk_driver"], valid_drivers)
            self.assertIsInstance(row["critical_dimension_detected"], bool)
            self.assertIsInstance(row["critical_floor_applied"], bool)
            self.assertEqual(
                row["risk_factors"]["warehouse_capacity"]["scope"],
                "warehouse_level",
            )

            if row["status"] == "insufficient_data":
                self.assertIsNone(row["overall_risk_score"])
                self.assertFalse(row["critical_floor_applied"])
            else:
                self.assertIsNotNone(row["overall_risk_score"])

    def test_no_duplicate_product_warehouse_pairs(self):
        result = self.tool.invoke({"analysis_period_days": 30})
        rows = result["risk_results"]
        pairs = [(r["product_id"], r["warehouse_id"]) for r in rows]
        self.assertEqual(len(pairs), len(set(pairs)))


if __name__ == "__main__":
    unittest.main()
