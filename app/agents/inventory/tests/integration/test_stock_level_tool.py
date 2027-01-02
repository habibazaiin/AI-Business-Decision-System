
import unittest

from datetime import date

from app.agents.inventory.tools.stock_level_tools import (
    create_stock_level_monitoring_tool
)


class TestStockLevelMonitoringToolIntegration(unittest.TestCase):

    def setUp(self):
        self.tool = create_stock_level_monitoring_tool()

    def test_tool_returns_database_stock_levels(self):
        result = self.tool.invoke({})

        stock_levels = result["stock_levels"]

        # Test 1: Database returned data
        self.assertGreater(len(stock_levels), 0)

        # Test 2: Record count matches returned records
        self.assertEqual(
            result["record_count"],
            len(stock_levels)
        )

        # Test 3: Required fields exist
        required_fields = {
            "product_id",
            "warehouse_id",
            "snapshot_date",
            "on_hand_quantity",
            "reserved_quantity",
            "available_quantity"
        }

        for row in stock_levels:
            self.assertTrue(required_fields.issubset(row.keys()))

        # Test 4: Snapshot date is serialized correctly
        for row in stock_levels:
            self.assertIsInstance(row["snapshot_date"], str)
            date.fromisoformat(row["snapshot_date"])

        # Test 5: Available quantity is correct
        for row in stock_levels:
            expected = (
                row["on_hand_quantity"]
                - row["reserved_quantity"]
            )

            self.assertEqual(
                row["available_quantity"],
                expected
            )

        print("\nAll StockLevel Tool integration tests passed!")
        print(f"Total records returned: {result['record_count']}")


if __name__ == "__main__":
    unittest.main()
