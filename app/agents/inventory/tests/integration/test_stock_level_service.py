
import unittest

from app.agents.inventory.services.stock_level_service import (
    StockLevelService
)


class TestStockLevelServiceIntegration(unittest.TestCase):

    def setUp(self):
        self.service = StockLevelService()

    def test_get_stock_levels(self):
        results = self.service.get_stock_levels()

        # Test 1: Service returns data
        self.assertGreater(len(results), 0)

        # Test 2: Required fields exist
        required_fields = {
            "product_id",
            "warehouse_id",
            "snapshot_date",
            "on_hand_quantity",
            "reserved_quantity",
            "available_quantity"
        }

        for row in results:
            self.assertTrue(required_fields.issubset(row.keys()))

        # Test 3: Available quantity is calculated correctly
        for row in results:
            expected = (
                row["on_hand_quantity"]
                - row["reserved_quantity"]
            )

            self.assertEqual(
                row["available_quantity"],
                expected
            )

        print("\nAll StockLevelService integration tests passed!")
        print(f"Total stock records: {len(results)}")


if __name__ == "__main__":
    unittest.main()
