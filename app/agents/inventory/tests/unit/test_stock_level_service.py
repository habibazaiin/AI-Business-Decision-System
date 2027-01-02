
import unittest
from unittest.mock import Mock
from datetime import date

from app.agents.inventory.services.stock_level_service import StockLevelService


class TestStockLevelService(unittest.TestCase):

    def setUp(self):
        self.mock_repository = Mock()
        self.service = StockLevelService(
            repository=self.mock_repository
        )

    def test_get_stock_levels_with_data(self):
        self.mock_repository.get_latest_snapshots.return_value = [
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_CAI",
                "snapshot_date": date(2026, 12, 21),
                "on_hand_quantity": 100,
                "reserved_quantity": 20,
                "available_quantity": 80,
            }
        ]

        result = self.service.get_stock_levels()

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["product_id"], "PROD_001")
        self.assertEqual(result[0]["available_quantity"], 80)

    def test_get_stock_levels_with_empty_data(self):
        self.mock_repository.get_latest_snapshots.return_value = []

        result = self.service.get_stock_levels()

        self.assertEqual(result, [])

    def test_get_stock_levels_multiple_products_and_warehouses(self):
        self.mock_repository.get_latest_snapshots.return_value = [
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_CAI",
                "snapshot_date": date(2026, 12, 21),
                "on_hand_quantity": 100,
                "reserved_quantity": 20,
                "available_quantity": 80,
            },
            {
                "product_id": "PROD_001",
                "warehouse_id": "WH_GIZ",
                "snapshot_date": date(2026, 12, 20),
                "on_hand_quantity": 50,
                "reserved_quantity": 10,
                "available_quantity": 40,
            },
        ]

        result = self.service.get_stock_levels()

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["warehouse_id"], "WH_CAI")
        self.assertEqual(result[1]["warehouse_id"], "WH_GIZ")

    def test_repository_is_called_once(self):
        self.mock_repository.get_latest_snapshots.return_value = []

        self.service.get_stock_levels()

        self.mock_repository.get_latest_snapshots.assert_called_once()


if __name__ == "__main__":
    unittest.main()
