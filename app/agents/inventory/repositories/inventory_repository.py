from sqlalchemy import text

from app.data.db import get_db_engine


class InventoryRepository:

    def get_latest_snapshots(self) -> list[dict]:

        query = text("""
            SELECT DISTINCT ON (product_id, warehouse_id)
                snapshot_id,
                product_id,
                warehouse_id,
                snapshot_date,
                on_hand_quantity,
                reserved_quantity
            FROM inventory.inventory_snapshots
            ORDER BY
                product_id,
                warehouse_id,
                snapshot_date DESC,
                snapshot_id DESC;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(query)

            return [
                dict(row)
                for row in result.mappings().all()
            ]