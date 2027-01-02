import math
import re
import sqlite3
import unittest
from datetime import date
from unittest.mock import Mock, patch

from app.agents.inventory.repositories.inventory_risk_repository import (
    InventoryRiskRepository,
)
from app.agents.inventory.repositories.reorder_point_repository import (
    ReorderPointRepository,
    non_cancelled_po_status_sql,
)
from app.agents.inventory.repositories.replenishment_requirement_repository import (
    ReplenishmentRequirementRepository,
)


class _StddevSampAggregate:
    """SQLite aggregate implementing PostgreSQL STDDEV_SAMP semantics."""

    def __init__(self):
        self.values: list[float] = []

    def step(self, value):
        if value is not None:
            self.values.append(float(value))

    def finalize(self):
        n = len(self.values)
        if n < 2:
            return None
        mean = sum(self.values) / n
        variance = sum((x - mean) ** 2 for x in self.values) / (n - 1)
        return math.sqrt(variance)


def _adapt_pg_sql_to_sqlite(pg_sql: str) -> str:
    """
    Adapt PostgreSQL-specific syntax in the captured repository SQL so the
    exact WHERE/FILTER/GROUP BY/HAVING/ORDER BY clauses can execute offline
    against an in-memory SQLite database with real SQL 3-valued NULL logic.
    """
    sql = pg_sql.replace("inventory.", "")
    sql = sql.replace("::float", "")
    sql = re.sub(r"\bBOOL_OR\(", "MAX(", sql)
    sql = re.sub(
        r"\b(po\.)?expected_arrival_date\s*-\s*(po\.)?order_date\b",
        lambda m: (
            f"CAST(julianday({m.group(1) or ''}expected_arrival_date) "
            f"- julianday({m.group(2) or ''}order_date) AS REAL)"
        ),
        sql,
    )

    # Translate PostgreSQL SELECT DISTINCT ON (...) ... ORDER BY ...
    distinct_match = re.match(
        r"^\s*SELECT\s+DISTINCT\s+ON\s*\((?P<part>[^)]+)\)\s+"
        r"(?P<cols>.*?)\s+FROM\s+(?P<from_where>.*?)\s+ORDER\s+BY\s+"
        r"(?P<order>.*?)\s*;?\s*$",
        sql,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if distinct_match:
        part = distinct_match.group("part").strip()
        cols = distinct_match.group("cols").strip()
        from_where = distinct_match.group("from_where").strip()
        order = distinct_match.group("order").strip()

        # Strip partition keys from ROW_NUMBER ORDER BY prefix cleanly by keeping full order
        sql = (
            f"WITH ranked AS ("
            f"SELECT {cols}, "
            f"ROW_NUMBER() OVER (PARTITION BY {part} ORDER BY {order}) AS _rn "
            f"FROM {from_where}"
            f") "
            f"SELECT * FROM ranked WHERE _rn = 1"
        )

    return sql


class _InMemoryPOExecutor:
    """Offline SQLite-backed fake SQLAlchemy engine for repository unit tests."""

    def __init__(self):
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.create_aggregate("STDDEV_SAMP", 1, _StddevSampAggregate)
        self.conn.executescript("""
            CREATE TABLE purchase_orders (
                purchase_order_id TEXT PRIMARY KEY,
                supplier_id TEXT,
                order_date TEXT,
                expected_arrival_date TEXT,
                status TEXT
            );
            CREATE TABLE purchase_order_items (
                po_item_id INTEGER PRIMARY KEY,
                purchase_order_id TEXT,
                product_id TEXT,
                warehouse_id TEXT,
                ordered_quantity INTEGER,
                received_quantity INTEGER,
                unit_cost REAL
            );
        """)
        self.captured_sql: list[str] = []

    def add_po(
        self,
        po_id: str,
        supplier_id: str,
        order_date: date | None,
        expected_arrival_date: date | None,
        status: str | None,
    ):
        self.conn.execute(
            """
            INSERT INTO purchase_orders (
                purchase_order_id, supplier_id, order_date,
                expected_arrival_date, status
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                po_id,
                supplier_id,
                order_date.isoformat() if order_date is not None else None,
                (
                    expected_arrival_date.isoformat()
                    if expected_arrival_date is not None
                    else None
                ),
                status,
            ),
        )

    def add_po_item(
        self,
        po_item_id: int,
        po_id: str,
        product_id: str,
        warehouse_id: str,
        ordered_quantity: int,
        received_quantity: int | None,
        unit_cost: float | None,
    ):
        self.conn.execute(
            """
            INSERT INTO purchase_order_items (
                po_item_id, purchase_order_id, product_id, warehouse_id,
                ordered_quantity, received_quantity, unit_cost
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                po_item_id,
                po_id,
                product_id,
                warehouse_id,
                ordered_quantity,
                received_quantity,
                unit_cost,
            ),
        )

    def make_fake_engine(self):
        executor = self

        class _FakeResult:
            def __init__(self, rows):
                self._rows = rows

            def mappings(self):
                return self

            def all(self):
                return self._rows

        class _FakeConnection:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def execute(self, statement, params=None):
                raw_sql = str(statement)
                executor.captured_sql.append(raw_sql)
                sqlite_sql = _adapt_pg_sql_to_sqlite(raw_sql)
                cur = executor.conn.execute(sqlite_sql)
                rows = []
                for row in cur.fetchall():
                    d = dict(row)
                    d.pop("_rn", None)
                    rows.append(d)
                return _FakeResult(rows)

        class _FakeEngine:
            def connect(self):
                return _FakeConnection()

        return _FakeEngine()

    def close(self):
        self.conn.close()


class TestCancelledPOLeadTimeRules(unittest.TestCase):

    def setUp(self):
        self.db = _InMemoryPOExecutor()
        self.repo = ReorderPointRepository()

    def tearDown(self):
        self.db.close()

    def _run_get_historical_lead_times(self):
        with patch(
            "app.agents.inventory.repositories.reorder_point_repository.get_db_engine",
            return_value=self.db.make_fake_engine(),
        ):
            return self.repo.get_historical_lead_times()

    def test_normal_received_and_pending_non_cancelled_pos_included(self):
        # 1. Normal received PO (4 days) + 2. Pending non-cancelled PO (6 days) -> avg 5.0, po_count 2
        self.db.add_po("PO_1", "SUP_1", date(2026, 11, 1), date(2026, 11, 5), "received")
        self.db.add_po_item(1, "PO_1", "P001", "WH_CAI", 100, 100, 10.0)

        self.db.add_po("PO_2", "SUP_1", date(2026, 11, 10), date(2026, 11, 16), "pending")
        self.db.add_po_item(2, "PO_2", "P001", "WH_CAI", 50, 0, 10.0)

        rows = self._run_get_historical_lead_times()
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["avg_lead_time_days"], 5.0)
        self.assertEqual(rows[0]["po_count"], 2)

    def test_fully_and_partially_received_cancelled_pos_excluded_both_spellings_and_casing(
        self,
    ):
        # Valid baseline PO: 4 days
        self.db.add_po("PO_OK", "SUP_1", date(2026, 11, 1), date(2026, 11, 5), "received")
        self.db.add_po_item(1, "PO_OK", "P001", "WH_CAI", 100, 100, 10.0)

        # Fully cancelled (received_quantity=0), British spelling
        self.db.add_po("PO_C1", "SUP_1", date(2026, 11, 1), date(2026, 11, 21), "cancelled")
        self.db.add_po_item(2, "PO_C1", "P001", "WH_CAI", 100, 0, 10.0)

        # Partially received cancelled (received_quantity=30 > 0) MUST still be excluded from lead time
        self.db.add_po("PO_C2", "SUP_1", date(2026, 11, 1), date(2026, 11, 30), "cancelled")
        self.db.add_po_item(3, "PO_C2", "P001", "WH_CAI", 100, 30, 10.0)

        # American spelling + uppercase + surrounding whitespace
        self.db.add_po("PO_C3", "SUP_1", date(2026, 11, 1), date(2026, 11, 25), "  CaNcElEd  ")
        self.db.add_po_item(4, "PO_C3", "P001", "WH_CAI", 100, 10, 10.0)

        # British spelling + uppercase + whitespace
        self.db.add_po("PO_C4", "SUP_1", date(2026, 11, 1), date(2026, 11, 28), " CANCELLED ")
        self.db.add_po_item(5, "PO_C4", "P001", "WH_CAI", 100, 0, 10.0)

        rows = self._run_get_historical_lead_times()
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["avg_lead_time_days"], 4.0)
        self.assertEqual(rows[0]["po_count"], 1)

    def test_null_status_is_preserved_not_silently_dropped_by_not_in(self):
        self.db.add_po("PO_NULL", "SUP_1", date(2026, 11, 1), date(2026, 11, 8), None)
        self.db.add_po_item(1, "PO_NULL", "P002", "WH_CAI", 50, 50, 12.0)

        rows = self._run_get_historical_lead_times()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["product_id"], "P002")
        self.assertAlmostEqual(rows[0]["avg_lead_time_days"], 7.0)
        self.assertEqual(rows[0]["po_count"], 1)
        self.assertIn(non_cancelled_po_status_sql("po.status"), self.db.captured_sql[0])

    def test_capability_8_reuses_shared_reorder_point_repository_lead_time_logic(self):
        mock_rop_repo = Mock()
        expected = [
            {
                "product_id": "P001",
                "warehouse_id": "WH_CAI",
                "avg_lead_time_days": 5.0,
                "po_count": 2,
            }
        ]
        mock_rop_repo.get_historical_lead_times.return_value = expected

        cap8_repo = ReplenishmentRequirementRepository(
            reorder_point_repository=mock_rop_repo
        )
        result = cap8_repo.get_historical_lead_times()

        mock_rop_repo.get_historical_lead_times.assert_called_once_with()
        self.assertEqual(result, expected)


class TestCancelledPOSupplierParticipationRules(unittest.TestCase):

    def setUp(self):
        self.db = _InMemoryPOExecutor()
        self.repo = InventoryRiskRepository()

    def tearDown(self):
        self.db.close()

    def _run_get_supplier_stats(self):
        with patch(
            "app.agents.inventory.repositories.inventory_risk_repository.get_db_engine",
            return_value=self.db.make_fake_engine(),
        ):
            return self.repo.get_historical_po_supplier_stats()

    def test_supplier_participation_counts_only_received_quantity_gt_zero(self):
        # 1. Received non-cancelled PO (SUP_1) -> counts for participation & lead time (4d)
        self.db.add_po("PO_REC", "SUP_1", date(2026, 11, 1), date(2026, 11, 5), "received")
        self.db.add_po_item(1, "PO_REC", "P001", "WH_CAI", 100, 100, 10.0)

        # 2. Partially received cancelled PO (SUP_2) -> counts for participation, EXCLUDED from lead time
        self.db.add_po("PO_PART_CANC", "SUP_2", date(2026, 11, 1), date(2026, 11, 25), " Canceled ")
        self.db.add_po_item(2, "PO_PART_CANC", "P001", "WH_CAI", 100, 25, 10.0)

        # 3. Fully cancelled PO (SUP_3, received=0) -> NOT counted anywhere
        self.db.add_po("PO_FULL_CANC", "SUP_3", date(2026, 11, 1), date(2026, 11, 20), "cancelled")
        self.db.add_po_item(3, "PO_FULL_CANC", "P001", "WH_CAI", 100, 0, 10.0)

        # 4. Pending PO with received=0 (SUP_4) -> NOT counted for supplier/po_count, counts for lead time (6d)
        self.db.add_po("PO_PEND", "SUP_4", date(2026, 11, 1), date(2026, 11, 7), "pending")
        self.db.add_po_item(4, "PO_PEND", "P001", "WH_CAI", 50, 0, 10.0)

        # 5. In-transit PO with received=0 (SUP_5) -> NOT counted for supplier/po_count, counts for lead time (8d)
        self.db.add_po("PO_TRANSIT", "SUP_5", date(2026, 11, 1), date(2026, 11, 9), "in_transit")
        self.db.add_po_item(5, "PO_TRANSIT", "P001", "WH_CAI", 50, 0, 10.0)

        rows = self._run_get_supplier_stats()
        self.assertEqual(len(rows), 1)
        row = rows[0]

        # Only SUP_1 (PO_REC) and SUP_2 (PO_PART_CANC) had received_quantity > 0
        self.assertEqual(row["supplier_count"], 2)
        self.assertEqual(row["po_count"], 2)

        # Lead-time population: PO_REC (4d), PO_PEND (6d), PO_TRANSIT (8d) -> mean=6.0, std=2.0, count=3
        # PO_PART_CANC (24d) and PO_FULL_CANC (19d) are BOTH excluded from lead-time stats!
        self.assertEqual(row["lead_time_po_count"], 3)
        self.assertAlmostEqual(row["avg_lead_time_days"], 6.0)
        self.assertAlmostEqual(row["lead_time_std"], 2.0)

    def test_open_unreceived_orders_do_not_fabricate_supplier_diversification(self):
        # SUP_1 fulfilled 2 received POs; SUP_2 only has pending/in_transit with received=0
        self.db.add_po("PO_1", "SUP_1", date(2026, 10, 1), date(2026, 10, 5), "received")
        self.db.add_po_item(1, "PO_1", "P001", "WH_CAI", 50, 50, 10.0)

        self.db.add_po("PO_2", "SUP_1", date(2026, 10, 10), date(2026, 10, 14), "received")
        self.db.add_po_item(2, "PO_2", "P001", "WH_CAI", 50, 50, 10.0)

        self.db.add_po("PO_3", "SUP_2", date(2026, 11, 1), date(2026, 11, 5), "pending")
        self.db.add_po_item(3, "PO_3", "P001", "WH_CAI", 50, 0, 10.0)

        self.db.add_po("PO_4", "SUP_3", date(2026, 11, 2), date(2026, 11, 6), "in_transit")
        self.db.add_po_item(4, "PO_4", "P001", "WH_CAI", 50, 0, 10.0)

        row = self._run_get_supplier_stats()[0]
        self.assertEqual(row["supplier_count"], 1)
        self.assertEqual(row["po_count"], 2)
        self.assertEqual(row["lead_time_po_count"], 4)

    def test_duplicate_po_items_do_not_inflate_po_supplier_or_lead_time_counts(self):
        # Single PO (PO_DUP) has 3 separate line items for the same (P001, WH_CAI)
        self.db.add_po("PO_DUP", "SUP_1", date(2026, 11, 1), date(2026, 11, 6), "received")
        self.db.add_po_item(1, "PO_DUP", "P001", "WH_CAI", 20, 20, 10.0)
        self.db.add_po_item(2, "PO_DUP", "P001", "WH_CAI", 30, 30, 10.0)
        self.db.add_po_item(3, "PO_DUP", "P001", "WH_CAI", 10, 0, 10.0)

        row = self._run_get_supplier_stats()[0]
        self.assertEqual(row["supplier_count"], 1)
        self.assertEqual(row["po_count"], 1)
        self.assertEqual(row["lead_time_po_count"], 1)
        self.assertAlmostEqual(row["avg_lead_time_days"], 5.0)
        self.assertIsNone(row["lead_time_std"])

    def test_fully_cancelled_only_pair_is_excluded_entirely(self):
        self.db.add_po("PO_ONLY_CANC", "SUP_1", date(2026, 11, 1), date(2026, 11, 5), "cancelled")
        self.db.add_po_item(1, "PO_ONLY_CANC", "P009", "WH_CAI", 50, 0, 10.0)

        rows = self._run_get_supplier_stats()
        self.assertEqual(rows, [])


class TestCancelledPOUnitCostRules(unittest.TestCase):

    def setUp(self):
        self.db = _InMemoryPOExecutor()
        self.repo = ReplenishmentRequirementRepository()

    def tearDown(self):
        self.db.close()

    def _run_pair_unit_costs(self):
        with patch(
            "app.agents.inventory.repositories.replenishment_requirement_repository.get_db_engine",
            return_value=self.db.make_fake_engine(),
        ):
            return self.repo.get_latest_unit_costs()

    def _run_product_unit_costs(self):
        with patch(
            "app.agents.inventory.repositories.replenishment_requirement_repository.get_db_engine",
            return_value=self.db.make_fake_engine(),
        ):
            return self.repo.get_product_latest_unit_costs()

    def test_non_cancelled_po_with_zero_received_and_valid_cost_is_eligible(self):
        self.db.add_po("PO_OPEN", "SUP_1", date(2026, 12, 1), date(2026, 12, 10), "pending")
        self.db.add_po_item(1, "PO_OPEN", "P001", "WH_CAI", 100, 0, 55.5)

        pair_rows = self._run_pair_unit_costs()
        prod_rows = self._run_product_unit_costs()

        self.assertEqual(len(pair_rows), 1)
        self.assertAlmostEqual(pair_rows[0]["unit_cost"], 55.5)
        self.assertEqual(len(prod_rows), 1)
        self.assertAlmostEqual(prod_rows[0]["unit_cost"], 55.5)

    def test_partially_received_cancelled_po_is_eligible_and_fully_cancelled_excluded(
        self,
    ):
        # Older received PO: 40.0
        self.db.add_po("PO_OLD", "SUP_1", date(2026, 11, 1), date(2026, 11, 5), "received")
        self.db.add_po_item(1, "PO_OLD", "P001", "WH_CAI", 100, 100, 40.0)

        # Newer partially received cancelled PO (received=10 > 0): 48.0 -> ELIGIBLE!
        self.db.add_po("PO_PART", "SUP_1", date(2026, 11, 15), date(2026, 11, 20), " Cancelled ")
        self.db.add_po_item(2, "PO_PART", "P001", "WH_CAI", 100, 10, 48.0)

        # Even newer fully cancelled PO (received=0, American spelling): 999.0 -> EXCLUDED!
        self.db.add_po("PO_FULL", "SUP_1", date(2026, 12, 1), date(2026, 12, 6), " CANCELED ")
        self.db.add_po_item(3, "PO_FULL", "P001", "WH_CAI", 100, 0, 999.0)

        pair_rows = self._run_pair_unit_costs()
        prod_rows = self._run_product_unit_costs()

        self.assertEqual(len(pair_rows), 1)
        self.assertAlmostEqual(pair_rows[0]["unit_cost"], 48.0)
        self.assertEqual(pair_rows[0]["po_item_id"], 2)
        self.assertAlmostEqual(prod_rows[0]["unit_cost"], 48.0)

    def test_null_zero_negative_costs_and_missing_order_date_are_excluded(self):
        self.db.add_po("PO_VALID", "SUP_1", date(2026, 11, 1), date(2026, 11, 5), "received")
        self.db.add_po_item(1, "PO_VALID", "P001", "WH_CAI", 50, 50, 25.0)

        # Newer NULL cost
        self.db.add_po("PO_NULL_C", "SUP_1", date(2026, 12, 1), date(2026, 12, 5), "received")
        self.db.add_po_item(2, "PO_NULL_C", "P001", "WH_CAI", 50, 50, None)

        # Newer 0 cost
        self.db.add_po("PO_ZERO_C", "SUP_1", date(2026, 12, 2), date(2026, 12, 6), "received")
        self.db.add_po_item(3, "PO_ZERO_C", "P001", "WH_CAI", 50, 50, 0.0)

        # Newer negative cost
        self.db.add_po("PO_NEG_C", "SUP_1", date(2026, 12, 3), date(2026, 12, 7), "received")
        self.db.add_po_item(4, "PO_NEG_C", "P001", "WH_CAI", 50, 50, -15.0)

        # Missing order_date
        self.db.add_po("PO_NODATE", "SUP_1", None, date(2026, 12, 8), "received")
        self.db.add_po_item(5, "PO_NODATE", "P001", "WH_CAI", 50, 50, 99.0)

        pair_rows = self._run_pair_unit_costs()
        self.assertEqual(len(pair_rows), 1)
        self.assertAlmostEqual(pair_rows[0]["unit_cost"], 25.0)
        self.assertEqual(pair_rows[0]["po_item_id"], 1)

    def test_null_status_and_deterministic_pair_and_product_latest_ordering(self):
        # Same order_date tie-breaker: higher po_item_id wins deterministically
        self.db.add_po("PO_A", "SUP_1", date(2026, 12, 1), date(2026, 12, 5), None)
        self.db.add_po_item(10, "PO_A", "P001", "WH_CAI", 50, 0, 30.0)
        self.db.add_po_item(15, "PO_A", "P001", "WH_CAI", 50, 0, 35.0)

        # Another warehouse has a newer order_date -> wins product-level latest cost
        self.db.add_po("PO_B", "SUP_1", date(2026, 12, 5), date(2026, 12, 10), "received")
        self.db.add_po_item(20, "PO_B", "P001", "WH_ALX", 50, 50, 42.0)

        pair_rows = {
            (r["product_id"], r["warehouse_id"]): r
            for r in self._run_pair_unit_costs()
        }
        prod_rows = {
            r["product_id"]: r for r in self._run_product_unit_costs()
        }

        self.assertAlmostEqual(pair_rows[("P001", "WH_CAI")]["unit_cost"], 35.0)
        self.assertEqual(pair_rows[("P001", "WH_CAI")]["po_item_id"], 15)
        self.assertAlmostEqual(pair_rows[("P001", "WH_ALX")]["unit_cost"], 42.0)
        self.assertAlmostEqual(prod_rows["P001"]["unit_cost"], 42.0)
        self.assertEqual(prod_rows["P001"]["po_item_id"], 20)


if __name__ == "__main__":
    unittest.main()
