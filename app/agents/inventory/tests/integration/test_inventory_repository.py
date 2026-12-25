import unittest

from sqlalchemy import text

from app.data.db import get_db_engine
from app.agents.inventory.repositories.inventory_repository import (
    InventoryRepository
)


class TestInventoryRepository(unittest.TestCase):

    def setUp(self):
        self.repository = InventoryRepository()

    def test_get_latest_snapshots(self):
        results = self.repository.get_latest_snapshots()

        self.assertGreater(len(results), 0)

        pairs = [
            (row["product_id"], row["warehouse_id"])
            for row in results
        ]

        self.assertEqual(len(pairs), len(set(pairs)))

        for row in results:
            self.assertIn("on_hand_quantity", row)
            self.assertIn("reserved_quantity", row)
            self.assertIn("snapshot_date", row)
            self.assertNotIn("available_quantity", row)

        query = text("""
            SELECT
                product_id,
                warehouse_id,
                MAX(snapshot_date) AS latest_date
            FROM inventory.inventory_snapshots
            GROUP BY product_id, warehouse_id
        """)

        with get_db_engine().connect() as connection:
            latest_dates = {
                (row["product_id"], row["warehouse_id"]): row["latest_date"]
                for row in connection.execute(query).mappings().all()
            }

        for row in results:
            pair = (row["product_id"], row["warehouse_id"])

            self.assertEqual(
                row["snapshot_date"],
                latest_dates[pair]
            )

        print("\nAll InventoryRepository tests passed!")
        print(f"Total records returned: {len(results)}")


if __name__ == "__main__":
    unittest.main()