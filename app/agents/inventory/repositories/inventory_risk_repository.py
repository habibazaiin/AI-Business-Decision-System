
from datetime import date

from sqlalchemy import text

from app.data.db import get_db_engine
from app.agents.inventory.repositories.inventory_repository import (
    InventoryRepository,
)
from app.agents.inventory.repositories.reorder_point_repository import (
    non_cancelled_po_status_sql,
)


class InventoryRiskRepository:

    def __init__(self, inventory_repository=None):
        self.inventory_repository = (
            inventory_repository or InventoryRepository()
        )

    def get_latest_snapshots(self) -> list[dict]:
        return self.inventory_repository.get_latest_snapshots()

    def get_replenishment_policies(self) -> list[dict]:

        query = text("""
            SELECT DISTINCT ON (product_id, warehouse_id)
                policy_id,
                product_id,
                warehouse_id,
                safety_stock,
                reorder_level,
                target_stock_level,
                updated_at
            FROM inventory.replenishment_policies
            ORDER BY
                product_id,
                warehouse_id,
                updated_at DESC NULLS LAST,
                policy_id DESC;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(query)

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

    def get_snapshot_coverage_counts(
        self,
        analysis_period_days: int,
    ) -> list[dict]:

        query = text("""
            WITH latest AS (
                SELECT DISTINCT ON (product_id, warehouse_id)
                    product_id,
                    warehouse_id,
                    snapshot_date AS as_of_date
                FROM inventory.inventory_snapshots
                ORDER BY
                    product_id,
                    warehouse_id,
                    snapshot_date DESC,
                    snapshot_id DESC
            )
            SELECT
                l.product_id,
                l.warehouse_id,
                COUNT(DISTINCT s.snapshot_date) AS snapshot_days_count
            FROM latest AS l
            LEFT JOIN inventory.inventory_snapshots AS s
                ON s.product_id = l.product_id
               AND s.warehouse_id = l.warehouse_id
               AND s.snapshot_date >= (
                   l.as_of_date
                   - (:analysis_period_days - 1) * INTERVAL '1 day'
               )
               AND s.snapshot_date <= l.as_of_date
            GROUP BY
                l.product_id,
                l.warehouse_id
            ORDER BY
                l.product_id,
                l.warehouse_id;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(
                query,
                {"analysis_period_days": analysis_period_days},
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

    def get_historical_po_supplier_stats(self) -> list[dict]:

        non_cancelled_predicate = non_cancelled_po_status_sql("status")
        valid_lead_time_filter = (
            f"{non_cancelled_predicate} "
            "AND order_date IS NOT NULL "
            "AND expected_arrival_date IS NOT NULL "
            "AND expected_arrival_date >= order_date"
        )

        query = text(f"""
            WITH po_pair_observations AS (
                SELECT
                    poi.product_id,
                    poi.warehouse_id,
                    po.purchase_order_id,
                    po.supplier_id,
                    po.status,
                    po.order_date,
                    po.expected_arrival_date,
                    BOOL_OR(COALESCE(poi.received_quantity, 0) > 0)
                        AS has_received_units
                FROM inventory.purchase_order_items AS poi
                JOIN inventory.purchase_orders AS po
                    ON poi.purchase_order_id = po.purchase_order_id
                GROUP BY
                    poi.product_id,
                    poi.warehouse_id,
                    po.purchase_order_id,
                    po.supplier_id,
                    po.status,
                    po.order_date,
                    po.expected_arrival_date
            )
            SELECT
                product_id,
                warehouse_id,
                COUNT(DISTINCT supplier_id) FILTER (
                    WHERE has_received_units
                ) AS supplier_count,
                COUNT(DISTINCT purchase_order_id) FILTER (
                    WHERE has_received_units
                ) AS po_count,
                COUNT(DISTINCT purchase_order_id) FILTER (
                    WHERE {valid_lead_time_filter}
                ) AS lead_time_po_count,
                AVG(expected_arrival_date - order_date) FILTER (
                    WHERE {valid_lead_time_filter}
                )::float AS avg_lead_time_days,
                STDDEV_SAMP(expected_arrival_date - order_date) FILTER (
                    WHERE {valid_lead_time_filter}
                )::float AS lead_time_std
            FROM po_pair_observations
            GROUP BY
                product_id,
                warehouse_id
            HAVING
                COUNT(DISTINCT purchase_order_id) FILTER (
                    WHERE has_received_units
                ) > 0
                OR COUNT(DISTINCT purchase_order_id) FILTER (
                    WHERE {valid_lead_time_filter}
                ) > 0
            ORDER BY
                product_id,
                warehouse_id;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(query)

            return [dict(row) for row in result.mappings().all()]

    def get_warehouse_capacity_usage(self) -> list[dict]:

        query = text("""
            WITH latest AS (
                SELECT DISTINCT ON (product_id, warehouse_id)
                    product_id,
                    warehouse_id,
                    on_hand_quantity
                FROM inventory.inventory_snapshots
                ORDER BY
                    product_id,
                    warehouse_id,
                    snapshot_date DESC,
                    snapshot_id DESC
            )
            SELECT
                w.warehouse_id,
                w.warehouse_name,
                w.storage_capacity_m3::float AS storage_capacity_m3,
                COUNT(l.product_id) FILTER (
                    WHERE l.on_hand_quantity > 0
                ) AS stocked_sku_count,
                COUNT(l.product_id) FILTER (
                    WHERE l.on_hand_quantity > 0
                      AND (p.volume_m3 IS NULL OR p.volume_m3 <= 0)
                ) AS missing_volume_stocked_sku_count,
                COALESCE(
                    SUM(
                        CASE
                            WHEN l.on_hand_quantity > 0
                             AND p.volume_m3 IS NOT NULL
                             AND p.volume_m3 > 0
                            THEN l.on_hand_quantity * p.volume_m3
                            ELSE 0
                        END
                    ),
                    0
                )::float AS used_volume_m3
            FROM shared.warehouses AS w
            LEFT JOIN latest AS l
                ON l.warehouse_id = w.warehouse_id
            LEFT JOIN shared.products AS p
                ON p.product_id = l.product_id
            GROUP BY
                w.warehouse_id,
                w.warehouse_name,
                w.storage_capacity_m3
            ORDER BY
                w.warehouse_id;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(query)

            return [dict(row) for row in result.mappings().all()]

    def get_product_active_flags(self) -> list[dict]:

        query = text("""
            SELECT
                product_id,
                is_active
            FROM shared.products
            ORDER BY product_id;
        """)

        engine = get_db_engine()

        with engine.connect() as connection:
            result = connection.execute(query)

            return [dict(row) for row in result.mappings().all()]
