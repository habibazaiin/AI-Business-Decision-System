
import unittest
from datetime import timedelta

from app.agents.inventory.repositories.replenishment_requirement_repository import (
    ReplenishmentRequirementRepository,
)


class TestReplenishmentRequirementRepository(unittest.TestCase):

    def setUp(self):
        self.repository = ReplenishmentRequirementRepository()

    def test_get_latest_snapshots(self):
        snapshots = self.repository.get_latest_snapshots()
        self.assertIsInstance(snapshots, list)
        self.assertGreater(len(snapshots), 0)

    def test_get_replenishment_policies(self):
        policies = self.repository.get_replenishment_policies()
        self.assertIsInstance(policies, list)
        self.assertGreater(len(policies), 0)

    def test_get_sales_history(self):
        snapshots = self.repository.get_latest_snapshots()
        as_of_date = max(row["snapshot_date"] for row in snapshots)
        start_date = as_of_date - timedelta(days=29)

        sales = self.repository.get_sales_history(
            start_date=start_date,
            end_date=as_of_date,
        )
        self.assertIsInstance(sales, list)
        for row in sales:
            self.assertGreater(row["daily_sales_quantity"], 0)

    def test_get_open_incoming_shipments(self):
        snapshots = self.repository.get_latest_snapshots()
        as_of_date = max(row["snapshot_date"] for row in snapshots)

        shipments = self.repository.get_open_incoming_shipments(
            as_of_date=as_of_date
        )
        self.assertIsInstance(shipments, list)
        for row in shipments:
            self.assertGreater(
                row["ordered_quantity"] - row["received_quantity"],
                0,
            )

    def test_get_historical_lead_times(self):
        lead_times = self.repository.get_historical_lead_times()
        self.assertIsInstance(lead_times, list)
        self.assertGreater(len(lead_times), 0)

    def test_get_latest_unit_costs(self):
        costs = self.repository.get_latest_unit_costs()
        self.assertIsInstance(costs, list)
        self.assertGreater(len(costs), 0)

        pairs = []
        for row in costs:
            self.assertGreater(row["unit_cost"], 0)
            self.assertIsNotNone(row["order_date"])
            pairs.append((row["product_id"], row["warehouse_id"]))

        self.assertEqual(len(pairs), len(set(pairs)))

    def test_get_product_latest_unit_costs(self):
        costs = self.repository.get_product_latest_unit_costs()
        self.assertIsInstance(costs, list)
        self.assertGreater(len(costs), 0)

        ids = []
        for row in costs:
            self.assertGreater(row["unit_cost"], 0)
            ids.append(row["product_id"])

        self.assertEqual(len(ids), len(set(ids)))

    def test_get_products_catalog(self):
        products = self.repository.get_products_catalog()
        self.assertIsInstance(products, list)
        self.assertGreater(len(products), 0)

        required = {
            "product_id",
            "product_name",
            "category",
            "volume_m3",
            "weight_kg",
            "is_active",
        }
        self.assertTrue(required.issubset(products[0].keys()))

    def test_get_warehouses(self):
        warehouses = self.repository.get_warehouses()
        self.assertIsInstance(warehouses, list)
        self.assertGreater(len(warehouses), 0)


if __name__ == "__main__":
    unittest.main()
