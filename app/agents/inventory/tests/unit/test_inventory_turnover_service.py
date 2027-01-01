
import unittest
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import Mock

from app.agents.inventory.services.inventory_turnover_service import (
    InventoryTurnoverService,
)


class TestInventoryTurnoverService(unittest.TestCase):

    def _build_daily_snapshots(
        self,
        product_id: str,
        warehouse_id: str,
        as_of_date: date,
        days: int,
        on_hand: int = 100,
    ) -> list[dict]:
        return [
            {
                "snapshot_id": i + 1,
                "product_id": product_id,
                "warehouse_id": warehouse_id,
                "snapshot_date": as_of_date - timedelta(days=i),
                "on_hand_quantity": on_hand,
                "reserved_quantity": 10,
            }
            for i in range(days)
        ]

    def setUp(self):
        self.as_of_date = date(2026, 12, 13)
        self.repository = Mock()

        self.repository.get_latest_snapshots.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "snapshot_date": self.as_of_date,
            "on_hand_quantity": 100,
            "reserved_quantity": 10,
        }]

        self.repository.get_daily_snapshots.return_value = (
            self._build_daily_snapshots(
                "P001", "WH001", self.as_of_date, days=30, on_hand=100
            )
        )

        # 60 units sold over 30 days on avg_inv 100 -> period=0.6, annualized=7.3 (healthy)
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": Decimal("60"),
        }]

        self.service = InventoryTurnoverService(self.repository)

    def test_healthy_turnover(self):
        result = self.service.analyze_turnover()[0]

        self.assertEqual(result["analysis_period_days"], 30)
        self.assertEqual(result["snapshot_days_count"], 30)
        self.assertEqual(result["average_inventory"], 100.0)
        self.assertEqual(result["units_sold"], 60)
        self.assertEqual(result["period_turnover_ratio"], 0.6)
        self.assertEqual(result["annualized_turnover_ratio"], 7.3)
        self.assertEqual(result["days_inventory_outstanding"], 50.0)
        self.assertEqual(result["status"], "healthy")
        self.assertIsNone(result["insufficient_data_reason"])

    def test_slow_moving_turnover(self):
        # 20 units sold over 30 days on avg_inv 100 -> period=0.2, annualized=2.43 (< 4.0)
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": Decimal("20"),
        }]

        result = self.service.analyze_turnover()[0]

        self.assertEqual(result["units_sold"], 20)
        self.assertEqual(result["period_turnover_ratio"], 0.2)
        self.assertEqual(result["annualized_turnover_ratio"], 2.43)
        self.assertEqual(result["days_inventory_outstanding"], 150.0)
        self.assertEqual(result["status"], "slow_moving")
        self.assertIsNone(result["insufficient_data_reason"])

    def test_fast_moving_turnover(self):
        # 120 units sold over 30 days on avg_inv 100 -> period=1.2, annualized=14.6 (>= 12.0)
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": Decimal("120"),
        }]

        result = self.service.analyze_turnover()[0]

        self.assertEqual(result["units_sold"], 120)
        self.assertEqual(result["period_turnover_ratio"], 1.2)
        self.assertEqual(result["annualized_turnover_ratio"], 14.6)
        self.assertEqual(result["days_inventory_outstanding"], 25.0)
        self.assertEqual(result["status"], "fast_moving")
        self.assertIsNone(result["insufficient_data_reason"])

    def test_missing_sales_data_does_not_become_zero(self):
        self.repository.get_sales_history.return_value = []

        result = self.service.analyze_turnover()[0]

        self.assertIsNone(result["units_sold"])
        self.assertIsNone(result["period_turnover_ratio"])
        self.assertIsNone(result["annualized_turnover_ratio"])
        self.assertIsNone(result["days_inventory_outstanding"])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(
            result["insufficient_data_reason"],
            "missing_sales_data",
        )

    def test_explicit_zero_sales_records_returns_no_sales(self):
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": 0,
        }]

        result = self.service.analyze_turnover()[0]

        self.assertEqual(result["units_sold"], 0)
        self.assertIsNone(result["period_turnover_ratio"])
        self.assertIsNone(result["annualized_turnover_ratio"])
        self.assertIsNone(result["days_inventory_outstanding"])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(
            result["insufficient_data_reason"],
            "no_sales",
        )

    def test_partial_snapshot_coverage_meeting_threshold_succeeds(self):
        # 24 / 30 = 0.80 >= 0.80
        self.repository.get_daily_snapshots.return_value = (
            self._build_daily_snapshots(
                "P001", "WH001", self.as_of_date, days=24, on_hand=100
            )
        )

        result = self.service.analyze_turnover()[0]

        self.assertEqual(result["snapshot_days_count"], 24)
        self.assertEqual(result["status"], "healthy")
        self.assertIsNone(result["insufficient_data_reason"])

    def test_insufficient_snapshot_coverage_returns_insufficient_data(self):
        # 23 / 30 = 0.7667 < 0.80
        self.repository.get_daily_snapshots.return_value = (
            self._build_daily_snapshots(
                "P001", "WH001", self.as_of_date, days=23, on_hand=100
            )
        )

        result = self.service.analyze_turnover()[0]

        self.assertEqual(result["snapshot_days_count"], 23)
        self.assertIsNone(result["period_turnover_ratio"])
        self.assertIsNone(result["annualized_turnover_ratio"])
        self.assertIsNone(result["days_inventory_outstanding"])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(
            result["insufficient_data_reason"],
            "insufficient_snapshot_coverage",
        )

    def test_zero_average_inventory_returns_insufficient_data(self):
        self.repository.get_daily_snapshots.return_value = (
            self._build_daily_snapshots(
                "P001", "WH001", self.as_of_date, days=30, on_hand=0
            )
        )

        result = self.service.analyze_turnover()[0]

        self.assertEqual(result["average_inventory"], 0.0)
        self.assertIsNone(result["period_turnover_ratio"])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(
            result["insufficient_data_reason"],
            "zero_average_inventory",
        )

    def test_duplicate_snapshots_same_day_use_latest_snapshot_id(self):
        snaps = self._build_daily_snapshots(
            "P001", "WH001", self.as_of_date, days=24, on_hand=100
        )
        # Add an older duplicate on as_of_date that must NOT inflate snapshot_days_count
        snaps.append({
            "snapshot_id": 0,
            "product_id": "P001",
            "warehouse_id": "WH001",
            "snapshot_date": self.as_of_date,
            "on_hand_quantity": 999,
            "reserved_quantity": 0,
        })
        self.repository.get_daily_snapshots.return_value = snaps

        result = self.service.analyze_turnover()[0]

        self.assertEqual(result["snapshot_days_count"], 24)
        self.assertEqual(result["average_inventory"], 100.0)

    def test_individual_pair_windows_are_respected(self):
        self.repository.get_latest_snapshots.return_value = [
            {
                "product_id": "P001",
                "warehouse_id": "WH001",
                "snapshot_date": date(2026, 12, 13),
                "on_hand_quantity": 100,
                "reserved_quantity": 0,
            },
            {
                "product_id": "P002",
                "warehouse_id": "WH001",
                "snapshot_date": date(2026, 12, 10),
                "on_hand_quantity": 100,
                "reserved_quantity": 0,
            },
        ]

        self.repository.get_daily_snapshots.return_value = (
            self._build_daily_snapshots(
                "P001", "WH001", date(2026, 12, 13), days=30, on_hand=100
            )
            + self._build_daily_snapshots(
                "P002", "WH001", date(2026, 12, 10), days=30, on_hand=100
            )
        )

        # Sale on 2026-11-12 is outside P001's 30-day window (2026-11-14..2026-12-13)
        self.repository.get_sales_history.return_value = [
            {
                "product_id": "P001",
                "warehouse_id": "WH001",
                "movement_day": date(2026, 11, 12),
                "daily_sales_quantity": 500,
            },
            {
                "product_id": "P001",
                "warehouse_id": "WH001",
                "movement_day": date(2026, 12, 13),
                "daily_sales_quantity": 60,
            },
            {
                "product_id": "P002",
                "warehouse_id": "WH001",
                "movement_day": date(2026, 12, 10),
                "daily_sales_quantity": 60,
            },
        ]

        results = self.service.analyze_turnover()
        p001 = next(item for item in results if item["product_id"] == "P001")
        p002 = next(item for item in results if item["product_id"] == "P002")

        self.assertEqual(p001["units_sold"], 60)
        self.assertEqual(p002["units_sold"], 60)

    def test_empty_snapshots_returns_empty_list(self):
        self.repository.get_latest_snapshots.return_value = []
        self.assertEqual(self.service.analyze_turnover(), [])

    def test_invalid_parameters_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.service.analyze_turnover(analysis_period_days=0)

        with self.assertRaises(ValueError):
            self.service.analyze_turnover(low_turnover_threshold=0)

        with self.assertRaises(ValueError):
            self.service.analyze_turnover(
                low_turnover_threshold=10.0,
                high_turnover_threshold=10.0,
            )

        with self.assertRaises(ValueError):
            self.service.analyze_turnover(minimum_snapshot_coverage=0)

        with self.assertRaises(ValueError):
            self.service.analyze_turnover(minimum_snapshot_coverage=1.1)

    def test_exact_floating_point_boundaries_4_0_and_12_0_classify_correctly(self):
        # Avg inventory = 7300 over 30 days -> exact turnover = units_sold * 365 / (7300 * 30)
        # In naive binary float, (2400/7300)*(365/30) == 3.9999999999999996 and
        # (7200/7300)*(365/30) == 11.999999999999998.
        self.repository.get_latest_snapshots.return_value = [
            {
                "product_id": pid,
                "warehouse_id": "WH001",
                "snapshot_date": self.as_of_date,
                "on_hand_quantity": 7300,
                "reserved_quantity": 0,
            }
            for pid in ("P_399", "P_400", "P_1199", "P_1200")
        ]
        self.repository.get_daily_snapshots.return_value = (
            self._build_daily_snapshots("P_399", "WH001", self.as_of_date, days=30, on_hand=7300)
            + self._build_daily_snapshots("P_400", "WH001", self.as_of_date, days=30, on_hand=7300)
            + self._build_daily_snapshots("P_1199", "WH001", self.as_of_date, days=30, on_hand=7300)
            + self._build_daily_snapshots("P_1200", "WH001", self.as_of_date, days=30, on_hand=7300)
        )
        self.repository.get_sales_history.return_value = [
            {"product_id": "P_399", "warehouse_id": "WH001", "movement_day": self.as_of_date, "daily_sales_quantity": Decimal("2394")},
            {"product_id": "P_400", "warehouse_id": "WH001", "movement_day": self.as_of_date, "daily_sales_quantity": Decimal("2400")},
            {"product_id": "P_1199", "warehouse_id": "WH001", "movement_day": self.as_of_date, "daily_sales_quantity": Decimal("7194")},
            {"product_id": "P_1200", "warehouse_id": "WH001", "movement_day": self.as_of_date, "daily_sales_quantity": Decimal("7200")},
        ]

        by_pid = {
            row["product_id"]: row
            for row in self.service.analyze_turnover()
        }

        self.assertEqual(by_pid["P_399"]["annualized_turnover_ratio"], 3.99)
        self.assertEqual(by_pid["P_399"]["status"], "slow_moving")

        self.assertEqual(by_pid["P_400"]["annualized_turnover_ratio"], 4.0)
        self.assertEqual(by_pid["P_400"]["status"], "healthy")

        self.assertEqual(by_pid["P_1199"]["annualized_turnover_ratio"], 11.99)
        self.assertEqual(by_pid["P_1199"]["status"], "healthy")

        self.assertEqual(by_pid["P_1200"]["annualized_turnover_ratio"], 12.0)
        self.assertEqual(by_pid["P_1200"]["status"], "fast_moving")


if __name__ == "__main__":
    unittest.main()
