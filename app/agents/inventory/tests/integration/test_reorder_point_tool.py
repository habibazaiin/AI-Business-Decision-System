
import unittest
from datetime import date

from app.agents.inventory.tools.reorder_point_tools import (
    create_reorder_point_monitoring_tool,
)


class TestReorderPointMonitoringToolIntegration(unittest.TestCase):

    def setUp(self):
        self.tool = create_reorder_point_monitoring_tool()

    def test_reorder_point_tool_with_database(self):
        result = self.tool.invoke({
            "analysis_period_days": 30,
        })

        self.assertIsInstance(result, dict)
        self.assertIn("record_count", result)
        self.assertIn("reorder_results", result)

        rows = result["reorder_results"]
        self.assertIsInstance(rows, list)
        self.assertGreater(result["record_count"], 0)
        self.assertEqual(result["record_count"], len(rows))

        required_fields = {
            "product_id",
            "warehouse_id",
            "as_of_date",
            "on_hand_quantity",
            "reserved_quantity",
            "available_quantity",
            "incoming_quantity",
            "inventory_position",
            "safety_stock",
            "configured_reorder_level",
            "target_stock_level",
            "average_daily_demand",
            "demand_classification",
            "lead_time_days",
            "lead_time_source",
            "calculated_reorder_point",
            "preventive_reorder_threshold",
            "effective_reorder_point",
            "status",
            "insufficient_data_reason",
        }

        valid_statuses = {
            "below_safety_stock",
            "reorder_required",
            "preventive_reorder",
            "on_order_below_reorder",
            "near_reorder",
            "healthy",
            "insufficient_data",
        }

        valid_classifications = {
            "fast_moving",
            "medium_moving",
            "slow_moving",
            "insufficient_data",
        }

        valid_reasons = {
            "missing_policy",
            "invalid_policy",
            "missing_sales_data",
            "no_sales",
            "missing_lead_time",
            None,
        }

        valid_lt_sources = {
            "pair_historical_po",
            "product_historical_po",
            "caller_default",
            None,
        }

        for row in rows:
            self.assertTrue(required_fields.issubset(row.keys()))

            self.assertIsInstance(row["as_of_date"], str)
            date.fromisoformat(row["as_of_date"])

            self.assertEqual(
                row["inventory_position"],
                row["available_quantity"] + row["incoming_quantity"],
            )

            self.assertIn(row["status"], valid_statuses)
            self.assertIn(
                row["demand_classification"],
                valid_classifications,
            )
            self.assertIn(row["insufficient_data_reason"], valid_reasons)
            self.assertIn(row["lead_time_source"], valid_lt_sources)

            if row["status"] == "insufficient_data":
                self.assertIsNotNone(row["insufficient_data_reason"])
            else:
                self.assertIsNone(row["insufficient_data_reason"])

            if row["demand_classification"] != "fast_moving":
                self.assertIsNone(row["preventive_reorder_threshold"])

    def test_no_duplicate_product_warehouse_pairs(self):
        result = self.tool.invoke({
            "analysis_period_days": 30,
        })

        rows = result["reorder_results"]

        pairs = [
            (row["product_id"], row["warehouse_id"])
            for row in rows
        ]

        self.assertEqual(len(pairs), len(set(pairs)))


if __name__ == "__main__":
    unittest.main()
