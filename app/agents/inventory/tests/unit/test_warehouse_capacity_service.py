
import unittest
from datetime import date, timedelta
from unittest.mock import Mock

from app.agents.inventory.services.warehouse_capacity_service import (
    WarehouseCapacityService,
)


class TestWarehouseCapacityService(unittest.TestCase):

    def setUp(self):
        self.as_of_date = date(2026, 12, 13)
        self.repository = Mock()

        self.repository.get_warehouses.return_value = [
            {
                "warehouse_id": "WH_CAI",
                "warehouse_name": "Cairo Central",
                "region": "Cairo",
                "storage_capacity_m3": 100.0,
            },
        ]

        self.repository.get_products_catalog.return_value = [
            {
                "product_id": "P001",
                "product_name": "Laptop",
                "category": "Electronics",
                "volume_m3": 0.5,
                "weight_kg": 2.0,
            },
            {
                "product_id": "P002",
                "product_name": "Chair",
                "category": "Furniture",
                "volume_m3": 1.0,
                "weight_kg": 10.0,
            },
        ]

        # 80 on_hand (incl. 20 reserved) * 0.5 = 40 m3 (40% optimal)
        # reserved_volume_m3 = 20 * 0.5 = 10 m3 (informational ONLY, not added)
        self.repository.get_latest_snapshots.return_value = [
            {
                "product_id": "P001",
                "warehouse_id": "WH_CAI",
                "snapshot_date": self.as_of_date,
                "on_hand_quantity": 80,
                "reserved_quantity": 20,
            },
        ]

        self.repository.get_open_incoming_shipments.return_value = []

        self.service = WarehouseCapacityService(self.repository)

    def test_physical_occupancy_uses_on_hand_without_double_counting_reserved(self):
        payload = self.service.analyze_capacity()
        wh = payload["warehouse_results"][0]

        self.assertEqual(wh["used_volume_m3"], 40.0)
        self.assertEqual(wh["reserved_volume_m3"], 10.0)
        self.assertEqual(wh["available_capacity_m3"], 60.0)
        self.assertEqual(wh["overflow_volume_m3"], 0.0)
        self.assertEqual(wh["current_utilization_pct"], 40.0)
        self.assertEqual(wh["status"], "optimal")
        self.assertEqual(wh["projected_utilization_pct"], 40.0)
        self.assertEqual(wh["projected_status"], "optimal")
        self.assertFalse(wh["incoming_breach_risk"])
        self.assertTrue(wh["current_data_complete"])
        self.assertTrue(wh["incoming_volume_complete"])
        self.assertTrue(wh["projected_data_complete"])
        self.assertIsNone(wh["insufficient_data_reason"])

    def test_incoming_breach_risk_true_only_on_upward_crossing_into_breach_tier(self):
        # Current: 40 m3 (40% optimal) + incoming 50 units * 1.0 = 50 m3 -> 90 m3 (90% high)
        self.repository.get_open_incoming_shipments.return_value = [
            {
                "purchase_order_id": "PO_1",
                "product_id": "P002",
                "warehouse_id": "WH_CAI",
                "expected_arrival_date": self.as_of_date + timedelta(days=3),
                "status": "in_transit",
                "ordered_quantity": 50,
                "received_quantity": 0,
            }
        ]

        wh = self.service.analyze_capacity()["warehouse_results"][0]
        self.assertEqual(wh["status"], "optimal")
        self.assertEqual(wh["projected_utilization_pct"], 90.0)
        self.assertEqual(wh["projected_status"], "high")
        self.assertTrue(wh["incoming_breach_risk"])

        # Crossing optimal (40%) -> medium (76%) is NOT a breach tier -> False
        self.repository.get_open_incoming_shipments.return_value[0][
            "ordered_quantity"
        ] = 36
        wh_med = self.service.analyze_capacity()["warehouse_results"][0]
        self.assertEqual(wh_med["projected_status"], "medium")
        self.assertFalse(wh_med["incoming_breach_risk"])

        # Staying in same breach tier high (86%) -> high (90%) -> no upward tier crossing -> False
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 172  # 86 m3
        self.repository.get_open_incoming_shipments.return_value[0]["ordered_quantity"] = 4
        wh_same = self.service.analyze_capacity()["warehouse_results"][0]
        self.assertEqual(wh_same["status"], "high")
        self.assertEqual(wh_same["projected_status"], "high")
        self.assertFalse(wh_same["incoming_breach_risk"])

        # Crossing high (86%) -> critical (96%) -> True
        self.repository.get_open_incoming_shipments.return_value[0]["ordered_quantity"] = 10
        wh_crit = self.service.analyze_capacity()["warehouse_results"][0]
        self.assertEqual(wh_crit["projected_status"], "critical")
        self.assertTrue(wh_crit["incoming_breach_risk"])

        # Crossing critical (96%) -> over_capacity (105%) -> True
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 192  # 96 m3
        self.repository.get_open_incoming_shipments.return_value[0]["ordered_quantity"] = 9
        wh_over = self.service.analyze_capacity()["warehouse_results"][0]
        self.assertEqual(wh_over["status"], "critical")
        self.assertEqual(wh_over["projected_status"], "over_capacity")
        self.assertEqual(wh_over["projected_overflow_volume_m3"], 5.0)
        self.assertTrue(wh_over["incoming_breach_risk"])

    def test_incoming_shipments_filter_invalid_statuses_past_dates_and_negative_outstanding(self):
        self.repository.get_open_incoming_shipments.return_value = [
            {
                "product_id": "P002",
                "warehouse_id": "WH_CAI",
                "expected_arrival_date": self.as_of_date + timedelta(days=2),
                "status": "received",
                "ordered_quantity": 50,
                "received_quantity": 0,
            },
            {
                "product_id": "P002",
                "warehouse_id": "WH_CAI",
                "expected_arrival_date": self.as_of_date + timedelta(days=2),
                "status": "cancelled",
                "ordered_quantity": 50,
                "received_quantity": 0,
            },
            {
                "product_id": "P002",
                "warehouse_id": "WH_CAI",
                "expected_arrival_date": self.as_of_date - timedelta(days=1),
                "status": "pending",
                "ordered_quantity": 50,
                "received_quantity": 0,
            },
            {
                "product_id": "P002",
                "warehouse_id": "WH_CAI",
                "expected_arrival_date": self.as_of_date + timedelta(days=2),
                "status": "pending",
                "ordered_quantity": 10,
                "received_quantity": 15,  # negative outstanding rejected
            },
            {
                "product_id": "P002",
                "warehouse_id": "WH_CAI",
                "expected_arrival_date": self.as_of_date + timedelta(days=2),
                "status": "pending",
                "ordered_quantity": 20,
                "received_quantity": 5,  # valid: 15 outstanding -> 15 m3
            },
        ]

        wh = self.service.analyze_capacity()["warehouse_results"][0]
        self.assertEqual(wh["incoming_units"], 15)
        self.assertEqual(wh["incoming_volume_m3"], 15.0)
        self.assertEqual(wh["projected_used_volume_m3"], 55.0)

    def test_incomplete_incoming_volume_preserves_current_and_sets_projected_and_breach_none(self):
        self.repository.get_products_catalog.return_value.append({
            "product_id": "P_NOVOL",
            "product_name": "Unknown Volume Item",
            "category": "Misc",
            "volume_m3": None,
            "weight_kg": 1.0,
        })
        self.repository.get_open_incoming_shipments.return_value = [
            {
                "product_id": "P002",
                "warehouse_id": "WH_CAI",
                "expected_arrival_date": self.as_of_date + timedelta(days=2),
                "status": "pending",
                "ordered_quantity": 10,
                "received_quantity": 0,
            },
            {
                "product_id": "P_NOVOL",
                "warehouse_id": "WH_CAI",
                "expected_arrival_date": self.as_of_date + timedelta(days=3),
                "status": "in_transit",
                "ordered_quantity": 5,
                "received_quantity": 0,
            },
        ]

        payload = self.service.analyze_capacity()
        wh = payload["warehouse_results"][0]
        metrics = payload["metrics"]

        # Current occupancy preserved cleanly
        self.assertTrue(wh["current_data_complete"])
        self.assertEqual(wh["used_volume_m3"], 40.0)
        self.assertEqual(wh["status"], "optimal")

        # Incoming & projected suppressed — never partially calculated
        self.assertFalse(wh["incoming_volume_complete"])
        self.assertFalse(wh["projected_data_complete"])
        self.assertEqual(
            wh["insufficient_data_reason"],
            "missing_incoming_product_volume",
        )
        self.assertIsNone(wh["incoming_volume_m3"])
        self.assertIsNone(wh["projected_used_volume_m3"])
        self.assertIsNone(wh["projected_utilization_pct"])
        self.assertEqual(wh["projected_status"], "insufficient_data")
        self.assertIsNone(wh["incoming_breach_risk"])

        # Network current preserved, network projected withheld
        self.assertEqual(metrics["network_utilization_pct"], 40.0)
        self.assertIsNone(metrics["total_incoming_volume_m3"])
        self.assertIsNone(metrics["total_projected_used_volume_m3"])
        self.assertIsNone(metrics["network_projected_utilization_pct"])
        self.assertEqual(metrics["incomplete_incoming_warehouses"], 1)

    def test_network_utilization_is_volume_weighted_and_withheld_on_missing_capacity(self):
        # WH_1: 50 / 100 m3 (50%), WH_2: 100 / 900 m3 (11.11%)
        # Weighted = 150 / 1000 = 15.0% (unweighted average would be 30.56%)
        self.repository.get_warehouses.return_value = [
            {
                "warehouse_id": "WH_1",
                "warehouse_name": "Small",
                "region": "Cairo",
                "storage_capacity_m3": 100.0,
            },
            {
                "warehouse_id": "WH_2",
                "warehouse_name": "Large",
                "region": "Alex",
                "storage_capacity_m3": 900.0,
            },
        ]
        self.repository.get_latest_snapshots.return_value = [
            {
                "product_id": "P002",
                "warehouse_id": "WH_1",
                "snapshot_date": self.as_of_date,
                "on_hand_quantity": 50,
                "reserved_quantity": 0,
            },
            {
                "product_id": "P002",
                "warehouse_id": "WH_2",
                "snapshot_date": self.as_of_date,
                "on_hand_quantity": 100,
                "reserved_quantity": 0,
            },
        ]

        metrics = self.service.analyze_capacity()["metrics"]
        self.assertEqual(metrics["total_storage_capacity_m3"], 1000.0)
        self.assertEqual(metrics["total_used_volume_m3"], 150.0)
        self.assertEqual(metrics["network_utilization_pct"], 15.0)

        # Missing capacity on one warehouse must set total_storage_capacity_m3 and network metrics to None
        self.repository.get_warehouses.return_value[1]["storage_capacity_m3"] = None
        metrics_inc = self.service.analyze_capacity()["metrics"]
        self.assertIsNone(metrics_inc["total_storage_capacity_m3"])
        self.assertIsNone(metrics_inc["network_utilization_pct"])
        self.assertIsNone(metrics_inc["network_projected_utilization_pct"])
        self.assertEqual(metrics_inc["incomplete_capacity_warehouses"], 1)

    def test_empty_warehouse_is_retained_without_division_by_zero(self):
        self.repository.get_warehouses.return_value.append({
            "warehouse_id": "WH_EMPTY",
            "warehouse_name": "Empty Depot",
            "region": "Delta",
            "storage_capacity_m3": 500.0,
        })

        results = self.service.analyze_capacity()["warehouse_results"]
        empty_wh = next(r for r in results if r["warehouse_id"] == "WH_EMPTY")

        self.assertEqual(empty_wh["used_volume_m3"], 0.0)
        self.assertEqual(empty_wh["current_utilization_pct"], 0.0)
        self.assertEqual(empty_wh["status"], "underutilized")
        self.assertEqual(empty_wh["top_space_consumers"], [])
        self.assertEqual(empty_wh["category_volume_breakdown"], {})
        self.assertIsNone(empty_wh["as_of_date"])

    def test_inconsistent_snapshot_dates_are_preserved_and_disclosed(self):
        self.repository.get_warehouses.return_value.append({
            "warehouse_id": "WH_GIZ",
            "warehouse_name": "Giza",
            "region": "Giza",
            "storage_capacity_m3": 200.0,
        })
        self.repository.get_latest_snapshots.return_value.append({
            "product_id": "P002",
            "warehouse_id": "WH_GIZ",
            "snapshot_date": self.as_of_date - timedelta(days=2),
            "on_hand_quantity": 20,
            "reserved_quantity": 0,
        })

        payload = self.service.analyze_capacity()
        self.assertFalse(payload["snapshot_dates_consistent"])
        self.assertEqual(payload["as_of_date"], self.as_of_date)

        wh_giz = next(
            r for r in payload["warehouse_results"]
            if r["warehouse_id"] == "WH_GIZ"
        )
        self.assertEqual(wh_giz["as_of_date"], self.as_of_date - timedelta(days=2))
        self.assertTrue(
            any("Latest snapshot dates differed" in a for a in payload["assumptions"])
        )

    def test_top_space_consumers_and_category_breakdown(self):
        self.repository.get_latest_snapshots.return_value.append({
            "product_id": "P002",
            "warehouse_id": "WH_CAI",
            "snapshot_date": self.as_of_date,
            "on_hand_quantity": 60,  # 60 m3
            "reserved_quantity": 0,
        })
        # Total = 40 (P001) + 60 (P002) = 100 m3
        wh = self.service.analyze_capacity(
            top_space_consumers_limit=1
        )["warehouse_results"][0]

        self.assertEqual(len(wh["top_space_consumers"]), 1)
        self.assertEqual(wh["top_space_consumers"][0]["product_id"], "P002")
        self.assertEqual(
            wh["top_space_consumers"][0]["share_of_used_volume_pct"],
            60.0,
        )
        self.assertEqual(
            wh["category_volume_breakdown"]["Furniture"]["share_of_used_volume_pct"],
            60.0,
        )
        self.assertEqual(
            wh["category_volume_breakdown"]["Electronics"]["share_of_used_volume_pct"],
            40.0,
        )

    def test_invalid_parameters_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.service.analyze_capacity(warning_utilization_pct=90.0, high_utilization_pct=85.0)

        with self.assertRaises(ValueError):
            self.service.analyze_capacity(top_space_consumers_limit=0)


if __name__ == "__main__":
    unittest.main()
