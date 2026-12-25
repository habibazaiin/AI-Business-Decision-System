
import unittest

from app.agents.inventory.tools.stockout_detection_tools import (
    create_stockout_detection_tool
)


class TestStockoutDetectionToolIntegration(unittest.TestCase):

    def setUp(self):
        self.tool = create_stockout_detection_tool()

    def test_stockout_detection_tool_with_database(self):
        result = self.tool.invoke({
            "analysis_period_days": 30
        })

        # Result structure
        self.assertIsInstance(result, dict)
        self.assertIn("record_count", result)
        self.assertIn("stockout_results", result)

        # Database returned records
        self.assertGreater(result["record_count"], 0)

        rows = result["stockout_results"]

        # Record count consistency
        self.assertEqual(result["record_count"], len(rows))

        # Required fields
        required_fields = {
            "product_id",
            "warehouse_id",
            "as_of_date",
            "on_hand_quantity",
            "reserved_quantity",
            "available_quantity",
            "average_daily_demand",
            "days_of_inventory_remaining",
            "projected_stockout_date",
            "status",
            "incoming_quantity"
        }

        for row in rows:
            self.assertTrue(required_fields.issubset(row.keys()))

            self.assertIsInstance(row["as_of_date"], str)

            self.assertIn(
                row["status"],
                {
                    "out_of_stock",
                    "at_risk",
                    "healthy",
                    "insufficient_data"
                }
            )

    def test_no_duplicate_product_warehouse_pairs(self):
        result = self.tool.invoke({
            "analysis_period_days": 30
        })

        rows = result["stockout_results"]

        pairs = [
            (row["product_id"], row["warehouse_id"])
            for row in rows
        ]

        self.assertEqual(len(pairs), len(set(pairs)))


if __name__ == "__main__":
    unittest.main()
