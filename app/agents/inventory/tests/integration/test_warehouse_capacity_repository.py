
import unittest

from app.agents.inventory.repositories.warehouse_capacity_repository import (
    WarehouseCapacityRepository,
)


class TestWarehouseCapacityRepository(unittest.TestCase):

    def setUp(self):
        self.repository = WarehouseCapacityRepository()

    def test_get_warehouses(self):
        warehouses = self.repository.get_warehouses()

        self.assertIsInstance(warehouses, list)
        self.assertGreater(len(warehouses), 0)

        required_fields = {
            "warehouse_id",
            "warehouse_name",
            "region",
            "storage_capacity_m3",
        }
        self.assertTrue(required_fields.issubset(warehouses[0].keys()))

        ids = [row["warehouse_id"] for row in warehouses]
        self.assertEqual(len(ids), len(set(ids)))

    def test_get_latest_snapshots(self):
        snapshots = self.repository.get_latest_snapshots()

        self.assertIsInstance(snapshots, list)
        self.assertGreater(len(snapshots), 0)

    def test_get_products_catalog(self):
        products = self.repository.get_products_catalog()

        self.assertIsInstance(products, list)
        self.assertGreater(len(products), 0)

        required_fields = {
            "product_id",
            "product_name",
            "category",
            "volume_m3",
            "weight_kg",
        }
        self.assertTrue(required_fields.issubset(products[0].keys()))

        ids = [row["product_id"] for row in products]
        self.assertEqual(len(ids), len(set(ids)))

    def test_get_open_incoming_shipments(self):
        snapshots = self.repository.get_latest_snapshots()
        as_of_date = max(row["snapshot_date"] for row in snapshots)

        shipments = self.repository.get_open_incoming_shipments(
            as_of_date=as_of_date
        )

        self.assertIsInstance(shipments, list)
        for row in shipments:
            self.assertIn(
                row["status"].strip().lower(),
                {"pending", "in_transit"},
            )
            self.assertGreaterEqual(
                row["expected_arrival_date"],
                as_of_date,
            )
            self.assertGreater(
                row["ordered_quantity"] - row["received_quantity"],
                0,
            )


if __name__ == "__main__":
    unittest.main()
