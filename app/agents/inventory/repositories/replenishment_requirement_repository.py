
from datetime import date

from sqlalchemy import text

from app.data.db import get_db_engine
from app.agents.inventory.repositories.reorder_point_repository import (
    ReorderPointRepository,
    non_cancelled_po_status_sql,
)


class ReplenishmentRequirementRepository:

    def __init__(self, reorder_point_repository=None):
        self.reorder_point_repository = (
            reorder_point_repository or ReorderPointRepository()
        )

    def get_latest_snapshots(self) -> list[dict]:
        return self.reorder_point_repository.get_latest_snapshots()

    def get_replenishment_policies(self) -> list[dict]:
        return self.reorder_point_repository.get_replenishment_policies()

    def get_sales_history(
        self,
        start_date: date,
        end_date: date,
    ) -> list[dict]:
        return self.reorder_point_repository.get_sales_history(
            start_date=start_date,
            end_date=end_date,
        )

    def get_open_incoming_shipments(
        self,
        as_of_date: date,
    ) -> list[dict]:
        return self.reorder_point_repository.get_open_incoming_shipments(
            as_of_date=as_of_date
        )

    def get_historical_lead_times(self) -> list[dict]:
        return self.reorder_point_repository.get_historical_lead_times()

    def get_latest_unit_costs(self) -> list[dict]:

        non_cancelled_predicate = non_cancelled_po_status_sql("po.status")

        query = text(f"""
            SELECT DISTINCT ON (poi.product_id, poi.warehouse_id)
                poi.product_id,
                poi.warehouse_id,
                poi.unit_cost::float AS unit_cost,
                po.order_date,
                poi.po_item_id
            FROM inventory.purchase_order_items AS poi
            JOIN inventory.purchase_orders AS po
                ON poi.purchase_order_id = po.purchase_order_id
            WHERE poi.unit_cost IS NOT NULL
              AND poi.unit_cost > 0
              AND po.order_date IS NOT NULL
              AND (
                  {non_cancelled_predicate}
                  OR COALESCE(poi.received_quantity, 0) > 0
              )
            ORDER BY
                poi.product_id,
                poi.warehouse_id,
                po.order_date DESC,
                poi.po_item_id DESC;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(query)

            return [dict(row) for row in result.mappings().all()]

    def get_product_latest_unit_costs(self) -> list[dict]:

        non_cancelled_predicate = non_cancelled_po_status_sql("po.status")

        query = text(f"""
            SELECT DISTINCT ON (poi.product_id)
                poi.product_id,
                poi.unit_cost::float AS unit_cost,
                po.order_date,
                poi.po_item_id
            FROM inventory.purchase_order_items AS poi
            JOIN inventory.purchase_orders AS po
                ON poi.purchase_order_id = po.purchase_order_id
            WHERE poi.unit_cost IS NOT NULL
              AND poi.unit_cost > 0
              AND po.order_date IS NOT NULL
              AND (
                  {non_cancelled_predicate}
                  OR COALESCE(poi.received_quantity, 0) > 0
              )
            ORDER BY
                poi.product_id,
                po.order_date DESC,
                poi.po_item_id DESC;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(query)

            return [dict(row) for row in result.mappings().all()]

    def get_products_catalog(self) -> list[dict]:

        query = text("""
            SELECT
                product_id,
                product_name,
                category,
                volume_m3::float AS volume_m3,
                weight_kg::float AS weight_kg,
                is_active
            FROM shared.products
            ORDER BY product_id;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(query)

            return [dict(row) for row in result.mappings().all()]

    def get_warehouses(self) -> list[dict]:

        query = text("""
            SELECT
                warehouse_id,
                warehouse_name,
                region,
                storage_capacity_m3::float AS storage_capacity_m3
            FROM shared.warehouses
            ORDER BY warehouse_id;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(query)

            return [dict(row) for row in result.mappings().all()]
