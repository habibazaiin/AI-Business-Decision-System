
from datetime import date

from sqlalchemy import text

from app.data.db import get_db_engine
from app.agents.inventory.repositories.inventory_repository import (
    InventoryRepository,
)


class InventoryTurnoverRepository:

    def __init__(self, inventory_repository=None):
        self.inventory_repository = (
            inventory_repository or InventoryRepository()
        )

    def get_latest_snapshots(self) -> list[dict]:
        return self.inventory_repository.get_latest_snapshots()

    def get_daily_snapshots(
        self,
        start_date: date,
        end_date: date,
    ) -> list[dict]:

        query = text("""
            SELECT DISTINCT ON (product_id, warehouse_id, snapshot_date)
                snapshot_id,
                product_id,
                warehouse_id,
                snapshot_date,
                on_hand_quantity,
                reserved_quantity
            FROM inventory.inventory_snapshots
            WHERE snapshot_date >= CAST(:start_date AS date)
              AND snapshot_date <= CAST(:end_date AS date)
            ORDER BY
                product_id,
                warehouse_id,
                snapshot_date,
                snapshot_id DESC;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(
                query,
                {
                    "start_date": start_date,
                    "end_date": end_date,
                },
            )

            return [dict(row) for row in result.mappings().all()]

    def get_sales_history(
        self,
        start_date: date,
        end_date: date,
    ) -> list[dict]:

        query = text("""
            SELECT
                product_id,
                warehouse_id,
                movement_date::date AS movement_day,
                SUM(-quantity_change) AS daily_sales_quantity
            FROM inventory.inventory_movements
            WHERE movement_type = 'sale'
              AND quantity_change < 0
              AND movement_date >= CAST(:start_date AS date)
              AND movement_date < (
                  CAST(:end_date AS date) + INTERVAL '1 day'
              )
            GROUP BY
                product_id,
                warehouse_id,
                movement_date::date
            ORDER BY
                product_id,
                warehouse_id,
                movement_day;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(
                query,
                {
                    "start_date": start_date,
                    "end_date": end_date,
                },
            )

            return [dict(row) for row in result.mappings().all()]
