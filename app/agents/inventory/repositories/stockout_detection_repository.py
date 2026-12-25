
from datetime import date

from sqlalchemy import text

from app.data.db import get_db_engine
from app.agents.inventory.repositories.inventory_repository import (
    InventoryRepository,
)


class StockoutDetectionRepository:

    def __init__(self, inventory_repository=None):
        self.inventory_repository = (
            inventory_repository or InventoryRepository()
        )

    def get_latest_snapshots(self) -> list[dict]:
        return self.inventory_repository.get_latest_snapshots()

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

    def get_open_incoming_shipments(
        self,
        as_of_date: date,
    ) -> list[dict]:

        query = text("""
            SELECT
                po.purchase_order_id,
                poi.po_item_id,
                poi.product_id,
                poi.warehouse_id,
                po.expected_arrival_date,
                po.status,
                poi.ordered_quantity,
                COALESCE(poi.received_quantity, 0) AS received_quantity
            FROM inventory.purchase_order_items AS poi
            JOIN inventory.purchase_orders AS po
                ON poi.purchase_order_id = po.purchase_order_id
            WHERE LOWER(TRIM(po.status)) IN ('pending', 'in_transit')
              AND po.expected_arrival_date >= :as_of_date
              AND poi.ordered_quantity > COALESCE(poi.received_quantity, 0)
            ORDER BY
                poi.product_id,
                poi.warehouse_id,
                po.expected_arrival_date;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(
                query,
                {"as_of_date": as_of_date},
            )

            return [dict(row) for row in result.mappings().all()]
