
import unittest
from datetime import date

from app.agents.inventory.tools.overstock_detection_tools import (
    create_overstock_detection_tool,
)


class TestOverstockDetectionToolIntegration(unittest.TestCase):

    def setUp(self):
        self.tool = create_overstock_detection_tool()

    def test_overstock_detection_tool_with_database(self):
        result = self.tool.invoke({
            "analysis_period_days": 30,
            "max_days_of_supply": 120,
        })

        self.assertIsInstance(result, dict)
        self.assertIn("record_count", result)
        self.assertIn("overstock_results", result)

        rows = result["overstock_results"]
        self.assertIsInstance(rows, list)
        self.assertGreater(result["record_count"], 0)
        self.assertEqual(result["record_count"], len(rows))

        required_fields = {
            "product_id",
            "warehouse_id",
            "as_of_date",
            "on_hand_quantity",
            "reserved_quantity",
            "available_quantity",
            "target_stock_level",
            "excess_over_target",
            "average_daily_demand",
            "days_of_supply",
            "status",
            "overstock_reason",
        }

        valid_statuses = {
            "overstock",
            "healthy",
            "insufficient_data",
        }

        valid_reasons = {
            "exceeds_target_stock",
            "exceeds_days_of_supply",
            "both",
            None,
        }

        for row in rows:
            self.assertTrue(required_fields.issubset(row.keys()))

            self.assertIsInstance(row["as_of_date"], str)
            date.fromisoformat(row["as_of_date"])

            self.assertIn(row["status"], valid_statuses)
            self.assertIn(row["overstock_reason"], valid_reasons)

            if row["status"] == "overstock":
                self.assertIsNotNone(row["overstock_reason"])
            else:
                self.assertIsNone(row["overstock_reason"])

            if row["target_stock_level"] is None:
                self.assertIsNone(row["excess_over_target"])
            else:
                expected_excess = max(
                    row["available_quantity"] - row["target_stock_level"],
                    0,
                )
                self.assertEqual(
                    row["excess_over_target"],
                    expected_excess,
                )

    def test_no_duplicate_product_warehouse_pairs(self):
        result = self.tool.invoke({
            "analysis_period_days": 30,
            "max_days_of_supply": 120,
        })

        rows = result["overstock_results"]

        pairs = [
            (row["product_id"], row["warehouse_id"])
            for row in rows
        ]

        self.assertEqual(len(pairs), len(set(pairs)))


if __name__ == "__main__":
    unittest.main()
