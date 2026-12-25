
import unittest
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import Mock

from app.agents.inventory.services.replenishment_requirement_service import (
    ReplenishmentRequirementService,
)


class TestReplenishmentRequirementService(unittest.TestCase):

    def setUp(self):
        self.as_of_date = date(2026, 12, 13)
        self.repository = Mock()

        self.repository.get_warehouses.return_value = [{
            "warehouse_id": "WH_CAI",
            "warehouse_name": "Cairo Central",
            "region": "Cairo",
            "storage_capacity_m3": 500.0,
        }]

        self.repository.get_products_catalog.return_value = [{
            "product_id": "P001",
            "product_name": "Laptop",
            "category": "Electronics",
            "volume_m3": 0.5,
            "weight_kg": 2.0,
            "is_active": True,
        }]

        self.repository.get_latest_snapshots.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "snapshot_date": self.as_of_date,
            "on_hand_quantity": 120,
            "reserved_quantity": 20,
        }]

        self.repository.get_replenishment_policies.return_value = [{
            "policy_id": 1,
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "safety_stock": 20,
            "reorder_level": 50,
            "target_stock_level": 300,
        }]

        # 90 / 30 = 3.0/day -> fast_moving; lead_time = 5 -> calc ROP = 35; preventive = 60
        self.repository.get_sales_history.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "movement_day": self.as_of_date,
            "daily_sales_quantity": Decimal("90"),
        }]

        self.repository.get_open_incoming_shipments.return_value = []

        self.repository.get_historical_lead_times.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "avg_lead_time_days": 5.0,
            "po_count": 4,
        }]

        self.repository.get_latest_unit_costs.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "unit_cost": 100.0,
            "order_date": self.as_of_date - timedelta(days=5),
            "po_item_id": 10,
        }]

        self.repository.get_product_latest_unit_costs.return_value = [{
            "product_id": "P001",
            "unit_cost": 100.0,
            "order_date": self.as_of_date - timedelta(days=5),
            "po_item_id": 10,
        }]

        self.service = ReplenishmentRequirementService(self.repository)

    def test_no_replenishment_needed_when_healthy(self):
        payload = self.service.analyze_replenishment_requirements()
        row = payload["replenishment_results"][0]

        self.assertEqual(row["status"], "no_replenishment_needed")
        self.assertFalse(row["replenishment_required"])
        self.assertEqual(row["recommended_replenishment_quantity"], 0)
        self.assertTrue(row["quantity_complete"])
        self.assertEqual(row["estimated_replenishment_cost"], 0.0)
        self.assertEqual(row["required_volume_m3"], 0.0)
        self.assertFalse(row["urgent_low_stock_alert"])
        self.assertEqual(payload["metrics"]["total_recommended_units"], 0)
        self.assertTrue(
            payload["warehouse_replenishment_summary"][0]["capacity_feasible"]
        )

    def test_fast_moving_preventive_replenishment_quantity_cost_and_volume(self):
        # available = 55 <= preventive (60), > calc ROP (35) -> qty = 300 - 55 = 245
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 65
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 10

        payload = self.service.analyze_replenishment_requirements()
        row = payload["replenishment_results"][0]

        self.assertEqual(row["status"], "preventive_replenishment")
        self.assertTrue(row["replenishment_required"])
        self.assertEqual(row["recommended_replenishment_quantity"], 245)
        self.assertEqual(row["estimated_replenishment_cost"], 24500.0)
        self.assertEqual(row["required_volume_m3"], 122.5)
        self.assertEqual(payload["metrics"]["total_recommended_units"], 245)
        self.assertEqual(payload["metrics"]["total_estimated_cost"], 24500.0)
        self.assertTrue(
            payload["warehouse_replenishment_summary"][0]["capacity_feasible"]
        )

    def test_urgent_replenishment_uses_inventory_position_not_available_only(self):
        # available = 15 <= safety_stock (20), incoming = 85 -> inv_pos = 100 -> qty = 300 - 100 = 200
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 15
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0
        self.repository.get_open_incoming_shipments.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "expected_arrival_date": self.as_of_date + timedelta(days=3),
            "status": "in_transit",
            "ordered_quantity": 85,
            "received_quantity": 0,
        }]

        row = self.service.analyze_replenishment_requirements()[
            "replenishment_results"
        ][0]

        self.assertEqual(row["status"], "urgent_replenishment")
        self.assertTrue(row["replenishment_required"])
        self.assertTrue(row["urgent_low_stock_alert"])
        self.assertEqual(row["inventory_position"], 100)
        self.assertEqual(row["recommended_replenishment_quantity"], 200)

    def test_expedite_incoming_order_when_below_safety_but_position_meets_target(self):
        # available = 15 <= safety_stock (20), incoming = 300 -> inv_pos = 315 >= target (300)
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 15
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0
        self.repository.get_open_incoming_shipments.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "expected_arrival_date": self.as_of_date + timedelta(days=2),
            "status": "pending",
            "ordered_quantity": 300,
            "received_quantity": 0,
        }]

        row = self.service.analyze_replenishment_requirements()[
            "replenishment_results"
        ][0]

        self.assertEqual(row["status"], "expedite_incoming_order")
        self.assertFalse(row["replenishment_required"])
        self.assertTrue(row["urgent_low_stock_alert"])
        self.assertEqual(row["recommended_replenishment_quantity"], 0)
        self.assertTrue(row["quantity_complete"])

    def test_target_less_than_or_equal_effective_rop_returns_invalid_policy(self):
        # calc ROP = 35, target = 30 <= 35, available = 25 (triggered)
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 25
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0
        self.repository.get_replenishment_policies.return_value[0][
            "target_stock_level"
        ] = 30

        payload = self.service.analyze_replenishment_requirements()
        row = payload["replenishment_results"][0]

        self.assertEqual(row["status"], "insufficient_data")
        self.assertEqual(row["insufficient_data_reason"], "invalid_policy")
        self.assertIsNone(row["replenishment_required"])
        self.assertIsNone(row["recommended_replenishment_quantity"])
        self.assertFalse(row["quantity_complete"])
        self.assertEqual(payload["metrics"]["incomplete_quantity_items"], 1)
        self.assertIsNone(payload["metrics"]["total_recommended_units"])

    def test_below_safety_stock_with_missing_sales_returns_insufficient_data_with_urgent_alert(self):
        # available = 10 <= safety_stock (20), sales missing -> do NOT invent qty, preserve urgent alert
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 10
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0
        self.repository.get_sales_history.return_value = []

        payload = self.service.analyze_replenishment_requirements()
        row = payload["replenishment_results"][0]

        self.assertEqual(row["status"], "insufficient_data")
        self.assertEqual(
            row["insufficient_data_reason"],
            "missing_sales_data",
        )
        self.assertIsNone(row["replenishment_required"])
        self.assertIsNone(row["recommended_replenishment_quantity"])
        self.assertTrue(row["urgent_low_stock_alert"])
        finding_titles = [f["title"] for f in payload["findings"]]
        self.assertIn(
            "Urgent Low Stock With Incomplete Demand or Policy Data",
            finding_titles,
        )

    def test_missing_snapshot_for_active_product_returns_insufficient_data_not_zero_stock(self):
        self.repository.get_products_catalog.return_value.append({
            "product_id": "P_NOSNAP",
            "product_name": "Missing Snap Item",
            "category": "Electronics",
            "volume_m3": 0.2,
            "weight_kg": 1.0,
            "is_active": True,
        })

        payload = self.service.analyze_replenishment_requirements()
        row = next(
            r for r in payload["replenishment_results"]
            if r["product_id"] == "P_NOSNAP"
        )

        self.assertEqual(row["status"], "insufficient_data")
        self.assertEqual(row["insufficient_data_reason"], "missing_snapshot")
        self.assertIsNone(row["available_quantity"])
        self.assertIsNone(row["inventory_position"])
        self.assertIsNone(row["replenishment_required"])
        self.assertIsNone(row["recommended_replenishment_quantity"])
        self.assertFalse(row["quantity_complete"])
        self.assertIsNone(payload["metrics"]["total_recommended_units"])

    def test_discontinued_product_is_not_applicable_even_without_snapshot(self):
        self.repository.get_products_catalog.return_value.append({
            "product_id": "P_OLD",
            "product_name": "Legacy Item",
            "category": "Legacy",
            "volume_m3": 0.1,
            "weight_kg": 0.5,
            "is_active": False,
        })

        payload = self.service.analyze_replenishment_requirements()
        row = next(
            r for r in payload["replenishment_results"]
            if r["product_id"] == "P_OLD"
        )

        self.assertEqual(row["status"], "not_applicable_discontinued")
        self.assertFalse(row["replenishment_required"])
        self.assertEqual(row["recommended_replenishment_quantity"], 0)
        self.assertTrue(row["quantity_complete"])
        self.assertEqual(payload["metrics"]["incomplete_quantity_items"], 0)

    def test_unknown_product_or_warehouse_metadata_returns_explicit_insufficient_data(self):
        self.repository.get_latest_snapshots.return_value.extend([
            {
                "product_id": "P_UNKNOWN",
                "warehouse_id": "WH_CAI",
                "snapshot_date": self.as_of_date,
                "on_hand_quantity": 50,
                "reserved_quantity": 0,
            },
            {
                "product_id": "P001",
                "warehouse_id": "WH_UNKNOWN",
                "snapshot_date": self.as_of_date,
                "on_hand_quantity": 50,
                "reserved_quantity": 0,
            },
        ])

        results = self.service.analyze_replenishment_requirements()[
            "replenishment_results"
        ]
        unk_prod = next(r for r in results if r["product_id"] == "P_UNKNOWN")
        unk_wh = next(r for r in results if r["warehouse_id"] == "WH_UNKNOWN")

        self.assertEqual(unk_prod["status"], "insufficient_data")
        self.assertEqual(
            unk_prod["insufficient_data_reason"],
            "missing_product_metadata",
        )
        self.assertIsNone(unk_prod["replenishment_required"])
        self.assertFalse(unk_prod["quantity_complete"])

        self.assertEqual(unk_wh["status"], "insufficient_data")
        self.assertEqual(
            unk_wh["insufficient_data_reason"],
            "missing_warehouse_metadata",
        )
        self.assertIsNone(unk_wh["replenishment_required"])
        self.assertFalse(unk_wh["quantity_complete"])

    def test_capacity_infeasible_detected_via_reused_warehouse_capacity_service(self):
        # WH capacity = 100 m3, current on_hand=50 * 0.5 = 25 m3 -> avail = 75 m3
        # recommended qty = 300 - 50 = 250 * 0.5 = 125 m3 > 75 m3 -> capacity_feasible = False
        self.repository.get_warehouses.return_value[0]["storage_capacity_m3"] = 100.0
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 50
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0

        payload = self.service.analyze_replenishment_requirements()
        wh_sum = payload["warehouse_replenishment_summary"][0]

        self.assertEqual(wh_sum["total_required_volume_m3"], 125.0)
        self.assertEqual(wh_sum["projected_available_capacity_m3"], 75.0)
        self.assertFalse(wh_sum["capacity_feasible"])
        self.assertEqual(
            payload["metrics"]["capacity_infeasible_warehouses"], 1
        )

    def test_missing_unit_cost_and_volume_withhold_totals_and_capacity_feasibility(self):
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 50
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0
        self.repository.get_latest_unit_costs.return_value = []
        self.repository.get_product_latest_unit_costs.return_value = []
        self.repository.get_products_catalog.return_value[0]["volume_m3"] = None

        payload = self.service.analyze_replenishment_requirements()
        wh_sum = payload["warehouse_replenishment_summary"][0]

        self.assertEqual(payload["metrics"]["total_recommended_units"], 250)
        self.assertIsNone(payload["metrics"]["total_estimated_cost"])
        self.assertIsNone(payload["metrics"]["total_required_volume_m3"])
        self.assertEqual(payload["metrics"]["incomplete_cost_items"], 1)
        self.assertEqual(payload["metrics"]["incomplete_volume_items"], 1)
        self.assertIsNone(wh_sum["capacity_feasible"])

    def test_unit_cost_falls_back_to_product_latest_po_when_pair_cost_absent(
        self,
    ):
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 50
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0
        self.repository.get_latest_unit_costs.return_value = []
        self.repository.get_product_latest_unit_costs.return_value = [{
            "product_id": "P001",
            "unit_cost": 80.0,
            "order_date": self.as_of_date - timedelta(days=2),
            "po_item_id": 25,
        }]

        payload = self.service.analyze_replenishment_requirements()
        row = payload["replenishment_results"][0]

        self.assertEqual(row["unit_cost"], 80.0)
        self.assertEqual(row["unit_cost_source"], "product_latest_po")
        self.assertEqual(row["recommended_replenishment_quantity"], 250)
        self.assertEqual(row["estimated_replenishment_cost"], 20000.0)
        self.assertEqual(payload["metrics"]["total_estimated_cost"], 20000.0)

    def test_stale_snapshot_age_calculated_against_analysis_as_of_date(self):
        self.repository.get_warehouses.return_value.append({
            "warehouse_id": "WH_ALX",
            "warehouse_name": "Alexandria",
            "region": "Alex",
            "storage_capacity_m3": 500.0,
        })
        self.repository.get_latest_snapshots.return_value.append({
            "product_id": "P001",
            "warehouse_id": "WH_ALX",
            "snapshot_date": self.as_of_date - timedelta(days=3),
            "on_hand_quantity": 100,
            "reserved_quantity": 0,
        })
        self.repository.get_replenishment_policies.return_value.append({
            "policy_id": 2,
            "product_id": "P001",
            "warehouse_id": "WH_ALX",
            "safety_stock": 20,
            "reorder_level": 50,
            "target_stock_level": 300,
        })
        self.repository.get_sales_history.return_value.append({
            "product_id": "P001",
            "warehouse_id": "WH_ALX",
            "movement_day": self.as_of_date - timedelta(days=3),
            "daily_sales_quantity": Decimal("60"),
        })

        payload = self.service.analyze_replenishment_requirements()
        alx_row = next(
            r for r in payload["replenishment_results"]
            if r["warehouse_id"] == "WH_ALX"
        )

        self.assertEqual(alx_row["snapshot_date"], self.as_of_date - timedelta(days=3))
        self.assertEqual(alx_row["analysis_as_of_date"], self.as_of_date)
        self.assertTrue(alx_row["is_stale_snapshot"])
        self.assertEqual(alx_row["snapshot_age_days"], 3)
        self.assertEqual(payload["metrics"]["stale_snapshot_items"], 1)

    def test_invalid_parameters_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.service.analyze_replenishment_requirements(analysis_period_days=0)

        with self.assertRaises(ValueError):
            self.service.analyze_replenishment_requirements(
                preventive_consumption_threshold=1.0
            )

        with self.assertRaises(ValueError):
            self.service.analyze_replenishment_requirements(
                default_lead_time_days=-2.0
            )


if __name__ == "__main__":
    unittest.main()
