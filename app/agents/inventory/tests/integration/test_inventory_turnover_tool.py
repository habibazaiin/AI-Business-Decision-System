
import unittest
from datetime import date

from app.agents.inventory.tools.inventory_turnover_tools import (
    create_inventory_turnover_analysis_tool,
)


class TestInventoryTurnoverToolIntegration(unittest.TestCase):

    def setUp(self):
        self.tool = create_inventory_turnover_analysis_tool()

    def test_inventory_turnover_tool_with_database(self):
        result = self.tool.invoke({
            "analysis_period_days": 30,
            "low_turnover_threshold": 4.0,
            "high_turnover_threshold": 12.0,
            "minimum_snapshot_coverage": 0.8,
        })

        self.assertIsInstance(result, dict)
        self.assertIn("record_count", result)
        self.assertIn("turnover_results", result)

        rows = result["turnover_results"]
        self.assertIsInstance(rows, list)
        self.assertGreater(result["record_count"], 0)
        self.assertEqual(result["record_count"], len(rows))

        required_fields = {
            "product_id",
            "warehouse_id",
            "as_of_date",
            "analysis_period_days",
            "snapshot_days_count",
            "average_inventory",
            "units_sold",
            "period_turnover_ratio",
            "annualized_turnover_ratio",
            "days_inventory_outstanding",
            "status",
            "insufficient_data_reason",
        }

        valid_statuses = {
            "fast_moving",
            "healthy",
            "slow_moving",
            "insufficient_data",
        }

        valid_reasons = {
            "missing_sales_data",
            "no_sales",
            "insufficient_snapshot_coverage",
            "zero_average_inventory",
            None,
        }

        for row in rows:
            self.assertTrue(required_fields.issubset(row.keys()))

            self.assertIsInstance(row["as_of_date"], str)
            date.fromisoformat(row["as_of_date"])

            self.assertEqual(row["analysis_period_days"], 30)
            self.assertGreaterEqual(row["snapshot_days_count"], 0)
            self.assertLessEqual(row["snapshot_days_count"], 30)

            self.assertIn(row["status"], valid_statuses)
            self.assertIn(
                row["insufficient_data_reason"],
                valid_reasons,
            )

            if row["status"] == "insufficient_data":
                self.assertIsNotNone(row["insufficient_data_reason"])
                self.assertIsNone(row["period_turnover_ratio"])
                self.assertIsNone(row["annualized_turnover_ratio"])
                self.assertIsNone(row["days_inventory_outstanding"])
            else:
                self.assertIsNone(row["insufficient_data_reason"])
                self.assertIsNotNone(row["period_turnover_ratio"])
                self.assertIsNotNone(row["annualized_turnover_ratio"])
                self.assertIsNotNone(row["days_inventory_outstanding"])

    def test_no_duplicate_product_warehouse_pairs(self):
        result = self.tool.invoke({
            "analysis_period_days": 30,
        })

        rows = result["turnover_results"]

        pairs = [
            (row["product_id"], row["warehouse_id"])
            for row in rows
        ]

        self.assertEqual(len(pairs), len(set(pairs)))


if __name__ == "__main__":
    unittest.main()
