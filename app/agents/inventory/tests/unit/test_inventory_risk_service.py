
import unittest
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import Mock

from app.agents.inventory.services.inventory_risk_service import (
    InventoryRiskService,
)


class TestInventoryRiskService(unittest.TestCase):

    def setUp(self):
        self.as_of_date = date(2026, 12, 13)
        self.repository = Mock()

        self.repository.get_latest_snapshots.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "snapshot_date": self.as_of_date,
            "on_hand_quantity": 100,
            "reserved_quantity": 10,
        }]

        self.repository.get_replenishment_policies.return_value = [{
            "policy_id": 1,
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "safety_stock": 20,
            "reorder_level": 40,
            "target_stock_level": 150,
        }]

        self.repository.get_product_active_flags.return_value = [{
            "product_id": "P001",
            "is_active": True,
        }]

        # Constant daily sales of 2 units/day over 30 days -> CV = 0, DOS = 45d (healthy)
        self.repository.get_sales_history.return_value = [
            {
                "product_id": "P001",
                "warehouse_id": "WH_CAI",
                "movement_day": self.as_of_date - timedelta(days=i),
                "daily_sales_quantity": Decimal("2"),
            }
            for i in range(30)
        ]

        self.repository.get_snapshot_coverage_counts.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "snapshot_days_count": 30,
        }]

        self.repository.get_open_incoming_shipments.return_value = []

        self.repository.get_historical_po_supplier_stats.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "supplier_count": 3,
            "po_count": 5,
            "avg_lead_time_days": 4.0,
            "lead_time_std": 0.0,
        }]

        self.repository.get_warehouse_capacity_usage.return_value = [{
            "warehouse_id": "WH_CAI",
            "warehouse_name": "Cairo Central",
            "storage_capacity_m3": 1000.0,
            "stocked_sku_count": 10,
            "missing_volume_stocked_sku_count": 0,
            "used_volume_m3": 200.0,
        }]

        self.service = InventoryRiskService(self.repository)

    def test_healthy_product_and_low_warehouse_capacity(self):
        payload = self.service.assess_risks()
        row = payload["risk_results"][0]

        self.assertEqual(payload["record_count"], 1)
        self.assertEqual(row["stockout_risk_score"], 0)
        self.assertEqual(row["overstock_risk_score"], 0)
        self.assertEqual(row["demand_uncertainty_score"], 0)
        self.assertEqual(row["supplier_dependency_score"], 0)
        self.assertEqual(row["warehouse_capacity_score"], 0)
        self.assertEqual(row["weighted_risk_score"], 0.0)
        self.assertEqual(row["overall_risk_score"], 0.0)
        self.assertFalse(row["critical_dimension_detected"])
        self.assertFalse(row["critical_floor_applied"])
        self.assertEqual(row["status"], "low")
        self.assertIsNone(row["primary_risk_driver"])
        self.assertEqual(row["data_confidence"], 1.0)
        self.assertEqual(row["confidence_level"], "high")
        self.assertEqual(row["missing_dimensions"], [])

    def test_critical_floor_distinguishes_weighted_and_overall_score(self):
        # stockout=0, overstock=90 (policy>=65 & demand>=55), demand_uncertainty=35, supplier=0
        # weighted = (90*0.25 + 35*0.15) / 0.90 = 27.75 / 0.90 = 30.83
        # critical floor triggered -> overall = 75.0, critical_floor_applied = True
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 250
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0
        self.repository.get_replenishment_policies.return_value[0]["target_stock_level"] = 200

        # 20 days of 2 units + 10 days of 0 units -> mean=1.333, std=0.943, CV=0.707 (score 35),
        # DOS = 250 / 1.333 = 187.5 (> 180 -> demand_overstock=75), policy=65 -> overstock=90
        self.repository.get_sales_history.return_value = [
            {
                "product_id": "P001",
                "warehouse_id": "WH_CAI",
                "movement_day": self.as_of_date - timedelta(days=i),
                "daily_sales_quantity": Decimal("2"),
            }
            for i in range(20)
        ]

        row = self.service.assess_risks()["risk_results"][0]

        self.assertEqual(row["stockout_risk_score"], 0)
        self.assertEqual(row["overstock_risk_score"], 90)
        self.assertEqual(row["demand_uncertainty_score"], 35)
        self.assertEqual(row["supplier_dependency_score"], 0)
        self.assertEqual(row["weighted_risk_score"], 30.83)
        self.assertEqual(row["overall_risk_score"], 75.0)
        self.assertTrue(row["critical_dimension_detected"])
        self.assertTrue(row["critical_floor_applied"])
        self.assertEqual(row["status"], "critical")
        self.assertEqual(row["primary_risk_driver"], "overstock_risk")

    def test_critical_dimension_detected_without_floor_applied_when_weighted_already_high(self):
        # out_of_stock (100) + missing sales/overstock-demand -> stockout=100, overstock=0, supplier=75
        # Make stockout=100 (w=0.35), overstock=0 (w=0.25), demand=None, supplier=75 (w=0.15)
        # Or simpler: stockout=100 (0.35) only -> weighted = 100.0 >= 75.0
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 10
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 10
        self.repository.get_replenishment_policies.return_value = []
        self.repository.get_sales_history.return_value = []
        self.repository.get_historical_po_supplier_stats.return_value = []

        # available=0 -> stockout=100 (w=0.35), overstock=0 (w=0.25) -> weighted=35/0.60=58.33 < 75 -> floor applied
        # Let's test weighted >= 75: available=0 (stockout=100), plus supplier=75 (single supplier + std>=2)
        # Still 0.35*100 + 0.15*75 = 46.25 / 0.75 = 61.67.
        # To get weighted >= 75 with all non-null: stockout=85 (below safety stock), overstock=80? No, let's do:
        # available=15 <= safety_stock(20) -> stockout=85 (0.35), demand_uncertainty=90 (0.15), supplier=75 (0.15), policy=None & no target -> overstock=0? No, if available=15, mean=1, dos=15 -> overstock=0.
        # Wait: if available=15, safety_stock=20, target=None, sales missing -> stockout=85 (0.35) ONLY! (overstock=None, demand=None, supplier=None!)
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 15
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0
        self.repository.get_replenishment_policies.return_value = [{
            "policy_id": 1,
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "safety_stock": 20,
            "reorder_level": 40,
            "target_stock_level": None,
        }]
        self.repository.get_sales_history.return_value = []
        self.repository.get_historical_po_supplier_stats.return_value = []

        row = self.service.assess_risks()["risk_results"][0]

        # Only stockout_risk=85 available -> weighted=85.0 (>=75.0), confidence=0.35/0.90=0.39 (low)
        self.assertEqual(row["stockout_risk_score"], 85)
        self.assertEqual(row["weighted_risk_score"], 85.0)
        self.assertEqual(row["overall_risk_score"], 85.0)
        self.assertTrue(row["critical_dimension_detected"])
        self.assertFalse(row["critical_floor_applied"])
        self.assertEqual(row["status"], "critical")
        self.assertEqual(row["confidence_level"], "low")
        self.assertEqual(
            set(row["missing_dimensions"]),
            {"overstock_risk", "demand_uncertainty", "supplier_dependency"},
        )

    def test_warehouse_capacity_is_strictly_excluded_from_product_score_and_status(self):
        # Critical warehouse (98% full) must NOT elevate a healthy product's score or status
        self.repository.get_warehouse_capacity_usage.return_value[0]["used_volume_m3"] = 980.0

        payload = self.service.assess_risks()
        row = payload["risk_results"][0]
        wh = payload["warehouse_capacity_summary"][0]

        self.assertEqual(wh["utilization_pct"], 98.0)
        self.assertEqual(wh["warehouse_capacity_score"], 100)
        self.assertEqual(wh["status"], "critical")
        self.assertEqual(wh["scope"], "warehouse_level")

        # Product score and status remain completely uncontaminated
        self.assertEqual(row["warehouse_capacity_score"], 100)
        self.assertEqual(row["weighted_risk_score"], 0.0)
        self.assertEqual(row["overall_risk_score"], 0.0)
        self.assertFalse(row["critical_dimension_detected"])
        self.assertFalse(row["critical_floor_applied"])
        self.assertEqual(row["status"], "low")
        self.assertIsNone(row["primary_risk_driver"])
        self.assertEqual(
            row["risk_factors"]["warehouse_capacity"]["scope"],
            "warehouse_level",
        )
        self.assertFalse(
            row["risk_factors"]["warehouse_capacity"][
                "combined_overstock_capacity_pressure"
            ]
        )

    def test_combined_overstock_and_warehouse_pressure_reported_without_score_contamination(self):
        # Overstocked product (policy=65, demand=0 -> overstock=65; stockout=0, demand_unc=0, supplier=0)
        # Product weighted = (65 * 0.25) / 0.90 = 18.06 -> low (not inflated by warehouse 98%)
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 170
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 10
        self.repository.get_warehouse_capacity_usage.return_value[0]["used_volume_m3"] = 980.0

        payload = self.service.assess_risks()
        row = payload["risk_results"][0]

        self.assertEqual(row["overstock_risk_score"], 65)
        self.assertEqual(row["weighted_risk_score"], 18.06)
        self.assertEqual(row["overall_risk_score"], 18.06)
        self.assertEqual(row["status"], "low")
        self.assertTrue(
            row["risk_factors"]["warehouse_capacity"][
                "combined_overstock_capacity_pressure"
            ]
        )
        finding_titles = [f["title"] for f in payload["findings"]]
        self.assertIn(
            "Combined Overstock and Warehouse Capacity Pressure",
            finding_titles,
        )

    def test_stockout_simulation_respects_exact_expected_arrival_date(self):
        # available = 25, safety = 10, demand = 2/day -> depletes on day 13
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 25
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 0
        self.repository.get_replenishment_policies.return_value[0]["safety_stock"] = 10

        # Shipment arriving AFTER depletion (day 15) must NOT prevent stockout
        self.repository.get_open_incoming_shipments.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "expected_arrival_date": self.as_of_date + timedelta(days=15),
            "ordered_quantity": 100,
            "received_quantity": 0,
        }]
        row_late = self.service.assess_risks()["risk_results"][0]
        self.assertEqual(row_late["stockout_risk_score"], 70)

        # Shipment arriving BEFORE depletion (day 5) prevents stockout
        self.repository.get_open_incoming_shipments.return_value[0][
            "expected_arrival_date"
        ] = self.as_of_date + timedelta(days=5)
        row_early = self.service.assess_risks()["risk_results"][0]
        self.assertEqual(row_early["stockout_risk_score"], 35)

    def test_overstock_zero_target_requires_confirmed_discontinued_flag(self):
        self.repository.get_replenishment_policies.return_value[0]["target_stock_level"] = 0
        self.repository.get_sales_history.return_value = []

        # Active product with target=0 -> NOT auto-flagged as overstock
        self.repository.get_product_active_flags.return_value = [{
            "product_id": "P001",
            "is_active": True,
        }]
        row_active = self.service.assess_risks()["risk_results"][0]
        self.assertIsNone(row_active["overstock_risk_score"])
        self.assertEqual(
            row_active["risk_factors"]["overstock"]["target_policy_status"],
            "unconfirmed_zero_target",
        )

        # Confirmed discontinued product (is_active=False) with target=0 -> flagged
        self.repository.get_product_active_flags.return_value = [{
            "product_id": "P001",
            "is_active": False,
        }]
        row_disc = self.service.assess_risks()["risk_results"][0]
        self.assertEqual(row_disc["overstock_risk_score"], 80)
        self.assertEqual(
            row_disc["risk_factors"]["overstock"]["target_policy_status"],
            "confirmed_discontinued_zero_target",
        )

    def test_demand_uncertainty_requires_confirmed_snapshot_coverage(self):
        # 20 / 30 = 0.67 < 0.80 -> CV must not be computed
        self.repository.get_snapshot_coverage_counts.return_value[0][
            "snapshot_days_count"
        ] = 20

        row = self.service.assess_risks()["risk_results"][0]

        self.assertIsNone(row["demand_uncertainty_score"])
        self.assertIn("demand_uncertainty", row["missing_dimensions"])

    def test_supplier_dependency_insufficient_po_history_is_none_not_zero(self):
        self.repository.get_historical_po_supplier_stats.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "supplier_count": 1,
            "po_count": 1,
            "avg_lead_time_days": 4.0,
            "lead_time_std": None,
        }]

        row = self.service.assess_risks()["risk_results"][0]

        self.assertIsNone(row["supplier_dependency_score"])
        self.assertIn("supplier_dependency", row["missing_dimensions"])

    def test_supplier_dependency_distinguishes_concentration_variability_and_incoming(self):
        self.repository.get_historical_po_supplier_stats.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "supplier_count": 1,
            "po_count": 4,
            "avg_lead_time_days": 5.0,
            "lead_time_std": 2.5,
        }]
        self.repository.get_open_incoming_shipments.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "expected_arrival_date": self.as_of_date + timedelta(days=5),
            "ordered_quantity": 100,
            "received_quantity": 0,
        }]

        row = self.service.assess_risks()["risk_results"][0]
        factors = row["risk_factors"]["supplier_dependency"]

        # concentration=40, lt_var=35, incoming=25 (100/190=52.6%) -> 100
        self.assertEqual(factors["supplier_concentration_score"], 40)
        self.assertEqual(factors["lead_time_variability_score"], 35)
        self.assertEqual(factors["incoming_order_dependency_score"], 25)
        self.assertEqual(row["supplier_dependency_score"], 100)

    def test_supplier_concentration_and_lead_time_variability_use_independent_thresholds(
        self,
    ):
        # Case A: 3 received POs (incl. partially received cancelled), only 1 non-cancelled
        # -> po_count=3 >= 2 (concentration scored=40), lead_time_po_count=1 < 2 (lt_var=None)
        self.repository.get_historical_po_supplier_stats.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "supplier_count": 1,
            "po_count": 3,
            "lead_time_po_count": 1,
            "avg_lead_time_days": 5.0,
            "lead_time_std": 3.0,
        }]
        row_a = self.service.assess_risks()["risk_results"][0]
        factors_a = row_a["risk_factors"]["supplier_dependency"]
        self.assertEqual(factors_a["supplier_concentration_score"], 40)
        self.assertIsNone(factors_a["lead_time_variability_score"])
        self.assertEqual(factors_a["incoming_order_dependency_score"], 0)
        self.assertEqual(row_a["supplier_dependency_score"], 40)

        # Case B: 0 received POs (only pending unreceived POs), 3 schedule-valid POs
        # -> po_count=0 < 2 (concentration=None, no fake diversification),
        #    lead_time_po_count=3 >= 2 (lt_var=35)
        self.repository.get_historical_po_supplier_stats.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "supplier_count": 0,
            "po_count": 0,
            "lead_time_po_count": 3,
            "avg_lead_time_days": 5.0,
            "lead_time_std": 2.5,
        }]
        row_b = self.service.assess_risks()["risk_results"][0]
        factors_b = row_b["risk_factors"]["supplier_dependency"]
        self.assertIsNone(factors_b["supplier_concentration_score"])
        self.assertEqual(factors_b["lead_time_variability_score"], 35)
        self.assertEqual(factors_b["incoming_order_dependency_score"], 0)
        self.assertEqual(row_b["supplier_dependency_score"], 35)

    def test_lead_time_po_count_zero_does_not_fall_back_to_po_count(self):
        self.repository.get_historical_po_supplier_stats.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "supplier_count": 1,
            "po_count": 5,
            "lead_time_po_count": 0,
            "avg_lead_time_days": None,
            "lead_time_std": 2.5,
        }]
        row = self.service.assess_risks()["risk_results"][0]
        factors = row["risk_factors"]["supplier_dependency"]

        self.assertEqual(factors["supplier_concentration_score"], 40)
        self.assertIsNone(factors["lead_time_variability_score"])
        self.assertEqual(row["supplier_dependency_score"], 40)

    def test_lead_time_po_count_none_becomes_zero_without_fallback_or_crash(
        self,
    ):
        self.repository.get_historical_po_supplier_stats.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "supplier_count": 1,
            "po_count": 5,
            "lead_time_po_count": None,
            "avg_lead_time_days": 5.0,
            "lead_time_std": 2.5,
        }]
        row = self.service.assess_risks()["risk_results"][0]
        factors = row["risk_factors"]["supplier_dependency"]

        self.assertEqual(factors["supplier_concentration_score"], 40)
        self.assertIsNone(factors["lead_time_variability_score"])
        self.assertEqual(row["supplier_dependency_score"], 40)

    def test_missing_lead_time_po_count_key_uses_legacy_po_count_fallback(
        self,
    ):
        self.repository.get_historical_po_supplier_stats.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "supplier_count": 1,
            "po_count": 4,
            "avg_lead_time_days": 5.0,
            "lead_time_std": 2.5,
        }]
        row = self.service.assess_risks()["risk_results"][0]
        factors = row["risk_factors"]["supplier_dependency"]

        self.assertEqual(factors["supplier_concentration_score"], 40)
        self.assertEqual(factors["lead_time_variability_score"], 35)
        self.assertEqual(row["supplier_dependency_score"], 75)

    def test_po_count_none_becomes_zero(self):
        # With lead_time_po_count present and valid, only concentration is gated out
        self.repository.get_historical_po_supplier_stats.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "supplier_count": 1,
            "po_count": None,
            "lead_time_po_count": 3,
            "avg_lead_time_days": 5.0,
            "lead_time_std": 2.5,
        }]
        row = self.service.assess_risks()["risk_results"][0]
        factors = row["risk_factors"]["supplier_dependency"]

        self.assertIsNone(factors["supplier_concentration_score"])
        self.assertEqual(factors["lead_time_variability_score"], 35)
        self.assertEqual(row["supplier_dependency_score"], 35)

        # With lead_time_po_count absent and po_count=None -> both become 0 -> None score
        self.repository.get_historical_po_supplier_stats.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "supplier_count": 1,
            "po_count": None,
            "avg_lead_time_days": 5.0,
            "lead_time_std": 2.5,
        }]
        row_legacy = self.service.assess_risks()["risk_results"][0]
        self.assertIsNone(row_legacy["supplier_dependency_score"])

    def test_supplier_count_none_becomes_zero(self):
        self.repository.get_historical_po_supplier_stats.return_value = [{
            "product_id": "P001",
            "warehouse_id": "WH_CAI",
            "supplier_count": None,
            "po_count": 4,
            "lead_time_po_count": 4,
            "avg_lead_time_days": 5.0,
            "lead_time_std": 0.0,
        }]
        row = self.service.assess_risks()["risk_results"][0]
        factors = row["risk_factors"]["supplier_dependency"]

        self.assertIsNone(factors["supplier_concentration_score"])
        self.assertEqual(factors["lead_time_variability_score"], 0)
        self.assertEqual(factors["incoming_order_dependency_score"], 0)
        self.assertEqual(row["supplier_dependency_score"], 0)

    def test_insufficient_confidence_preserves_weighted_score_when_no_critical_dim(self):
        # Only overstock policy available (weight 0.25 -> confidence = 0.25/0.90 = 0.28 < 0.50)
        # overstock = 65 (not critical < 85) -> weighted preserved (65.0), overall=None, status=insufficient_data
        self.repository.get_latest_snapshots.return_value[0]["on_hand_quantity"] = 170
        self.repository.get_latest_snapshots.return_value[0]["reserved_quantity"] = 10
        self.repository.get_sales_history.return_value = []
        self.repository.get_historical_po_supplier_stats.return_value = []

        row = self.service.assess_risks()["risk_results"][0]

        self.assertEqual(row["overstock_risk_score"], 65)
        self.assertEqual(row["data_confidence"], 0.28)
        self.assertEqual(row["confidence_level"], "low")
        self.assertEqual(row["weighted_risk_score"], 65.0)
        self.assertIsNone(row["overall_risk_score"])
        self.assertFalse(row["critical_dimension_detected"])
        self.assertFalse(row["critical_floor_applied"])
        self.assertEqual(row["status"], "insufficient_data")

    def test_zero_available_dimensions_returns_none_scores_and_insufficient_data(self):
        self.repository.get_replenishment_policies.return_value = []
        self.repository.get_sales_history.return_value = []
        self.repository.get_historical_po_supplier_stats.return_value = []

        row = self.service.assess_risks()["risk_results"][0]

        self.assertIsNone(row["weighted_risk_score"])
        self.assertIsNone(row["overall_risk_score"])
        self.assertFalse(row["critical_dimension_detected"])
        self.assertFalse(row["critical_floor_applied"])
        self.assertEqual(row["data_confidence"], 0.0)
        self.assertEqual(row["status"], "insufficient_data")
        self.assertEqual(len(row["missing_dimensions"]), 4)

    def test_missing_volume_marks_warehouse_capacity_insufficient_data(self):
        self.repository.get_warehouse_capacity_usage.return_value[0][
            "missing_volume_stocked_sku_count"
        ] = 2

        payload = self.service.assess_risks()
        wh = payload["warehouse_capacity_summary"][0]

        self.assertIsNone(wh["utilization_pct"])
        self.assertIsNone(wh["warehouse_capacity_score"])
        self.assertEqual(wh["status"], "insufficient_data")

    def test_empty_snapshots_returns_empty_results(self):
        self.repository.get_latest_snapshots.return_value = []

        payload = self.service.assess_risks()

        self.assertEqual(payload["record_count"], 0)
        self.assertEqual(payload["risk_results"], [])

    def test_invalid_parameters_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.service.assess_risks(analysis_period_days=0)

        with self.assertRaises(ValueError):
            self.service.assess_risks(max_days_of_supply=0)

        with self.assertRaises(ValueError):
            self.service.assess_risks(minimum_confidence=0)

        with self.assertRaises(ValueError):
            self.service.assess_risks(minimum_snapshot_coverage=1.2)

        with self.assertRaises(ValueError):
            self.service.assess_risks(minimum_po_observations=1)


if __name__ == "__main__":
    unittest.main()
