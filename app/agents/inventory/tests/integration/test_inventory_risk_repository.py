
import unittest
from datetime import timedelta

from app.agents.inventory.repositories.inventory_risk_repository import (
    InventoryRiskRepository,
)


class TestInventoryRiskRepository(unittest.TestCase):

    def setUp(self):
        self.repository = InventoryRiskRepository()

    def test_get_latest_snapshots(self):
        snapshots = self.repository.get_latest_snapshots()
        self.assertIsInstance(snapshots, list)
        self.assertGreater(len(snapshots), 0)

    def test_get_replenishment_policies(self):
        policies = self.repository.get_replenishment_policies()
        self.assertIsInstance(policies, list)
        self.assertGreater(len(policies), 0)

        pairs = [(r["product_id"], r["warehouse_id"]) for r in policies]
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_get_snapshot_coverage_counts(self):
        counts = self.repository.get_snapshot_coverage_counts(
            analysis_period_days=30
        )
        self.assertIsInstance(counts, list)
        self.assertGreater(len(counts), 0)

        for row in counts:
            self.assertIn("product_id", row)
            self.assertIn("warehouse_id", row)
            self.assertGreaterEqual(row["snapshot_days_count"], 0)
            self.assertLessEqual(row["snapshot_days_count"], 30)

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

    def test_get_historical_po_supplier_stats(self):
        stats = self.repository.get_historical_po_supplier_stats()
        self.assertIsInstance(stats, list)
        self.assertGreater(len(stats), 0)

        required_fields = {
            "product_id",
            "warehouse_id",
            "supplier_count",
            "po_count",
            "avg_lead_time_days",
            "lead_time_std",
        }
        self.assertTrue(required_fields.issubset(stats[0].keys()))

    def test_get_warehouse_capacity_usage(self):
        warehouses = self.repository.get_warehouse_capacity_usage()
        self.assertIsInstance(warehouses, list)
        self.assertGreater(len(warehouses), 0)

        required_fields = {
            "warehouse_id",
            "warehouse_name",
            "storage_capacity_m3",
            "stocked_sku_count",
            "missing_volume_stocked_sku_count",
            "used_volume_m3",
        }
        self.assertTrue(required_fields.issubset(warehouses[0].keys()))

    def test_get_product_active_flags(self):
        flags = self.repository.get_product_active_flags()
        self.assertIsInstance(flags, list)
        self.assertGreater(len(flags), 0)

        for row in flags:
            self.assertIn("product_id", row)
            self.assertIn("is_active", row)
            self.assertIsInstance(row["is_active"], bool)


if __name__ == "__main__":
    unittest.main()
