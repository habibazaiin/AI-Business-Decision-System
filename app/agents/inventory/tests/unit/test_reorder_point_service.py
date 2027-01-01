
import unittest
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import Mock

from app.agents.inventory.services.reorder_point_service import (
    ReorderPointService,
)


class TestReorderPointService(unittest.TestCase):

    def setUp(self):
        self.as_of_date = date(2026, 12, 13)
        self.repository = Mock()

        self.repository.get_latest_snapshots.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "snapshot_date": self.as_of_date,
            "on_hand_quantity": 120,
            "reserved_quantity": 20,
        }]

        self.repository.get_replenishment_policies.return_value = [{
            "policy_id": 1,
            "product_id": "P001",
            "warehouse_id": "WH001",
            "safety_stock": 20,
            "reorder_level": 50,
            "target_stock_level": 300,
        }]

        # 90 units / 30 days = 3.0/day -> fast_moving (>= 2.5)
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": Decimal("90"),
        }]

        self.repository.get_open_incoming_shipments.return_value = []

        # Lead time 5 days -> calculated ROP = 3.0 * 5 + 20 = 35
        self.repository.get_historical_lead_times.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "avg_lead_time_days": 5.0,
            "po_count": 4,
        }]

        self.service = ReorderPointService(self.repository)

    def test_fast_moving_triggers_preventive_reorder_at_80_percent_consumption(self):
        # target = 300 -> 80% consumed = 60 remaining; available = 55 > calculated ROP (35)
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 65
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 10

        result = self.service.monitor_reorder_points()[0]

        self.assertEqual(result["demand_classification"], "fast_moving")
        self.assertEqual(result["available_quantity"], 55)
        self.assertEqual(result["calculated_reorder_point"], 35.0)
        self.assertEqual(result["preventive_reorder_threshold"], 60.0)
        self.assertEqual(result["effective_reorder_point"], 60.0)
        self.assertEqual(result["status"], "preventive_reorder")
        self.assertIsNone(result["insufficient_data_reason"])

    def test_fast_moving_reorder_required_takes_priority_over_preventive_reorder(self):
        # available = 30 <= calculated ROP (35) AND <= preventive (60), > safety_stock (20)
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 30
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0

        result = self.service.monitor_reorder_points()[0]

        self.assertEqual(result["demand_classification"], "fast_moving")
        self.assertEqual(result["status"], "reorder_required")

    def test_medium_moving_uses_demand_based_reorder_point_not_80_percent(self):
        # 60 / 30 = 2.0/day -> medium_moving; lead_time=5, safety=20 -> ROP=30
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": Decimal("60"),
        }]
        # available = 50 -> 83.3% of target (300) consumed, yet healthy (> 30 * 1.15 = 34.5)
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 50
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0

        result = self.service.monitor_reorder_points()[0]

        self.assertEqual(result["demand_classification"], "medium_moving")
        self.assertIsNone(result["preventive_reorder_threshold"])
        self.assertEqual(result["calculated_reorder_point"], 30.0)
        self.assertEqual(result["status"], "healthy")

        # available = 33 -> near_reorder (30 < 33 <= 34.5)
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 33
        result_near = self.service.monitor_reorder_points()[0]
        self.assertEqual(result_near["status"], "near_reorder")

        # available = 28 -> reorder_required (28 <= 30, > safety_stock 20)
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 28
        result_req = self.service.monitor_reorder_points()[0]
        self.assertEqual(result_req["status"], "reorder_required")

    def test_slow_moving_does_not_trigger_unnecessary_early_reorder(self):
        # 15 / 30 = 0.5/day -> slow_moving (< 1.0); lead_time=4, safety=10 -> ROP=12
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": Decimal("15"),
        }]
        self.repository.get_replenishment_policies.return_value[0]["safety_stock"] = 10
        self.repository.get_historical_lead_times.return_value[0]["avg_lead_time_days"] = 4.0

        # available = 13 -> > 95% of target (300) consumed and within 15% of ROP (12),
        # yet slow_moving avoids preventive & early near_reorder alerts
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 13
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0

        result = self.service.monitor_reorder_points()[0]

        self.assertEqual(result["demand_classification"], "slow_moving")
        self.assertIsNone(result["preventive_reorder_threshold"])
        self.assertEqual(result["calculated_reorder_point"], 12.0)
        self.assertEqual(result["status"], "healthy")

        # available = 12 -> triggers reorder_required when actually at ROP
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 12
        result_rop = self.service.monitor_reorder_points()[0]
        self.assertEqual(result_rop["status"], "reorder_required")

    def test_incoming_purchase_order_prevents_duplicate_reorder_alert(self):
        # fast_moving, available = 50 <= preventive (60), incoming = 50 -> position = 100 > 60
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 50
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0
        self.repository.get_open_incoming_shipments.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "expected_arrival_date": self.as_of_date + timedelta(days=3),
            "ordered_quantity": 50,
            "received_quantity": 0,
        }]

        result = self.service.monitor_reorder_points()[0]

        self.assertEqual(result["incoming_quantity"], 50)
        self.assertEqual(result["inventory_position"], 100)
        self.assertEqual(result["status"], "on_order_below_reorder")

    def test_below_safety_stock_has_highest_operational_priority(self):
        # available = 15 <= safety_stock (20), even with incoming PO = 200
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 15
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0
        self.repository.get_open_incoming_shipments.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "expected_arrival_date": self.as_of_date + timedelta(days=2),
            "ordered_quantity": 200,
            "received_quantity": 0,
        }]

        result = self.service.monitor_reorder_points()[0]

        self.assertEqual(result["status"], "below_safety_stock")
        self.assertIsNone(result["insufficient_data_reason"])

    def test_missing_sales_history_returns_insufficient_data_not_slow_moving(self):
        self.repository.get_sales_history.return_value = []

        result = self.service.monitor_reorder_points()[0]

        self.assertIsNone(result["average_daily_demand"])
        self.assertEqual(result["demand_classification"], "insufficient_data")
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(
            result["insufficient_data_reason"],
            "missing_sales_data",
        )

    def test_zero_sales_records_returns_no_sales_insufficient_data(self):
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": 0,
        }]

        result = self.service.monitor_reorder_points()[0]

        self.assertEqual(result["average_daily_demand"], 0)
        self.assertEqual(result["demand_classification"], "insufficient_data")
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["insufficient_data_reason"], "no_sales")

    def test_missing_lead_time_returns_insufficient_data_unless_default_supplied(self):
        self.repository.get_historical_lead_times.return_value = []

        result = self.service.monitor_reorder_points()[0]

        self.assertIsNone(result["lead_time_days"])
        self.assertIsNone(result["lead_time_source"])
        self.assertIsNone(result["calculated_reorder_point"])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(
            result["insufficient_data_reason"],
            "missing_lead_time",
        )

        # With explicit caller default
        result_with_default = self.service.monitor_reorder_points(
            default_lead_time_days=6.0
        )[0]
        self.assertEqual(result_with_default["lead_time_days"], 6.0)
        self.assertEqual(
            result_with_default["lead_time_source"],
            "caller_default",
        )
        self.assertEqual(
            result_with_default["calculated_reorder_point"],
            38.0,
        )
        self.assertEqual(result_with_default["status"], "healthy")

    def test_product_level_lead_time_fallback_used_when_pair_missing(self):
        self.repository.get_historical_lead_times.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_OTHER",
            "avg_lead_time_days": 6.0,
            "po_count": 3,
        }]

        result = self.service.monitor_reorder_points()[0]

        self.assertEqual(result["lead_time_days"], 6.0)
        self.assertEqual(
            result["lead_time_source"],
            "product_historical_po",
        )
        self.assertEqual(result["calculated_reorder_point"], 38.0)

    def test_fast_moving_with_missing_target_stock_falls_back_to_demand_rop(self):
        self.repository.get_replenishment_policies.return_value[0][
            "target_stock_level"
        ] = None
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 50
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0

        result = self.service.monitor_reorder_points()[0]

        self.assertEqual(result["demand_classification"], "fast_moving")
        self.assertIsNone(result["preventive_reorder_threshold"])
        self.assertEqual(result["calculated_reorder_point"], 35.0)
        self.assertEqual(result["effective_reorder_point"], 35.0)
        self.assertEqual(result["status"], "healthy")

    def test_missing_or_zero_or_invalid_policy_returns_insufficient_data(self):
        # Missing policy
        self.repository.get_replenishment_policies.return_value = []
        res_missing = self.service.monitor_reorder_points()[0]
        self.assertEqual(res_missing["status"], "insufficient_data")
        self.assertEqual(
            res_missing["insufficient_data_reason"],
            "missing_policy",
        )

        # All-zero inactive policy
        self.repository.get_replenishment_policies.return_value = [{
            "policy_id": 1,
            "product_id": "P001",
            "warehouse_id": "WH001",
            "safety_stock": 0,
            "reorder_level": 0,
            "target_stock_level": 0,
        }]
        res_zero = self.service.monitor_reorder_points()[0]
        self.assertEqual(res_zero["status"], "insufficient_data")
        self.assertEqual(
            res_zero["insufficient_data_reason"],
            "invalid_policy",
        )

        # Negative safety stock
        self.repository.get_replenishment_policies.return_value = [{
            "policy_id": 1,
            "product_id": "P001",
            "warehouse_id": "WH001",
            "safety_stock": -5,
            "reorder_level": 50,
            "target_stock_level": 100,
        }]
        res_neg = self.service.monitor_reorder_points()[0]
        self.assertEqual(res_neg["status"], "insufficient_data")
        self.assertEqual(
            res_neg["insufficient_data_reason"],
            "invalid_policy",
        )

    def test_empty_snapshots_returns_empty_list(self):
        self.repository.get_latest_snapshots.return_value = []
        self.assertEqual(self.service.monitor_reorder_points(), [])

    def test_invalid_parameters_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.service.monitor_reorder_points(analysis_period_days=0)

        with self.assertRaises(ValueError):
            self.service.monitor_reorder_points(
                slow_moving_daily_demand_threshold=0
            )

        with self.assertRaises(ValueError):
            self.service.monitor_reorder_points(
                slow_moving_daily_demand_threshold=2.5,
                fast_moving_daily_demand_threshold=2.5,
            )

        with self.assertRaises(ValueError):
            self.service.monitor_reorder_points(
                preventive_consumption_threshold=1.0
            )

        with self.assertRaises(ValueError):
            self.service.monitor_reorder_points(near_reorder_buffer_pct=-0.1)

        with self.assertRaises(ValueError):
            self.service.monitor_reorder_points(default_lead_time_days=-1)

    def test_fast_moving_preventive_threshold_exact_ieee754_boundary(self):
        # target = 250, preventive_consumption_threshold = 0.8 -> exact threshold = 50.0
        # (in naive binary float, 250.0 * (1.0 - 0.8) == 49.99999999999999).
        # demand = 75/30 = 2.5/day (fast_moving), lead_time = 10, safety_stock = 10 -> calc ROP = 35.0
        self.repository.get_replenishment_policies.return_value[0]["safety_stock"] = 10
        self.repository.get_replenishment_policies.return_value[0]["target_stock_level"] = 250
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": Decimal("75"),
        }]
        self.repository.get_historical_lead_times.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH001",
            "avg_lead_time_days": 10.0,
            "po_count": 2,
        }]

        # Exact boundary: inventory_position == 50 == preventive_reorder_threshold
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 50
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0
        exact_res = self.service.monitor_reorder_points()[0]
        self.assertEqual(exact_res["preventive_reorder_threshold"], 50.0)
        self.assertEqual(exact_res["effective_reorder_point"], 50.0)
        self.assertEqual(exact_res["status"], "preventive_reorder")

        # Below threshold: inventory_position == 49 (> calc ROP 35) -> preventive_reorder
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 49
        below_res = self.service.monitor_reorder_points()[0]
        self.assertEqual(below_res["status"], "preventive_reorder")

        # Immediately above threshold (50.01 and 51) must NOT trigger preventive_reorder
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 50.01
        just_above_res = self.service.monitor_reorder_points()[0]
        self.assertEqual(just_above_res["status"], "near_reorder")

        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 51
        above_res = self.service.monitor_reorder_points()[0]
        self.assertEqual(above_res["status"], "near_reorder")


if __name__ == "__main__":
    unittest.main()
