
import unittest
from datetime import date

from app.agents.inventory.tools.replenishment_requirement_tools import (
    create_replenishment_requirement_analysis_tool,
)


class TestReplenishmentRequirementToolIntegration(unittest.TestCase):

    def setUp(self):
        self.tool = create_replenishment_requirement_analysis_tool()

    def test_replenishment_requirement_tool_with_database(self):
        result = self.tool.invoke({
            "analysis_period_days": 30,
        })

        self.assertIsInstance(result, dict)
        self.assertIn("record_count", result)
        self.assertIn("as_of_date", result)
        self.assertIn("replenishment_results", result)
        self.assertIn("warehouse_replenishment_summary", result)
        self.assertIn("metrics", result)
        self.assertIn("findings", result)
        self.assertIn("risks", result)
        self.assertIn("recommendations", result)
        self.assertIn("assumptions", result)

        rows = result["replenishment_results"]
        self.assertIsInstance(rows, list)
        self.assertGreater(result["record_count"], 0)
        self.assertEqual(result["record_count"], len(rows))

        if result["as_of_date"] is not None:
            date.fromisoformat(result["as_of_date"])

        required_fields = {
            "product_id",
            "warehouse_id",
            "snapshot_date",
            "analysis_as_of_date",
            "is_stale_snapshot",
            "snapshot_age_days",
            "available_quantity",
            "incoming_quantity",
            "inventory_position",
            "demand_classification",
            "lead_time_days",
            "calculated_reorder_point",
            "effective_reorder_point",
            "replenishment_required",
            "recommended_replenishment_quantity",
            "quantity_complete",
            "unit_cost",
            "estimated_replenishment_cost",
            "required_volume_m3",
            "urgent_low_stock_alert",
            "status",
            "insufficient_data_reason",
        }

        valid_statuses = {
            "urgent_replenishment",
            "expedite_incoming_order",
            "replenishment_required",
            "preventive_replenishment",
            "covered_by_incoming_orders",
            "no_replenishment_needed",
            "not_applicable_discontinued",
            "insufficient_data",
        }

        pairs = []
        for row in rows:
            self.assertTrue(required_fields.issubset(row.keys()))
            pairs.append((row["product_id"], row["warehouse_id"]))

            if row["snapshot_date"] is not None:
                date.fromisoformat(row["snapshot_date"])

            self.assertIn(row["status"], valid_statuses)

            if row["status"] == "insufficient_data":
                self.assertIsNone(row["replenishment_required"])
                self.assertIsNone(row["recommended_replenishment_quantity"])
                self.assertFalse(row["quantity_complete"])
                self.assertIsNotNone(row["insufficient_data_reason"])
            else:
                self.assertIsInstance(row["replenishment_required"], bool)
                self.assertTrue(row["quantity_complete"])
                self.assertIsNone(row["insufficient_data_reason"])
                if row["replenishment_required"]:
                    self.assertGreater(
                        row["recommended_replenishment_quantity"], 0
                    )
                else:
                    self.assertEqual(
                        row["recommended_replenishment_quantity"], 0
                    )

        self.assertEqual(len(pairs), len(set(pairs)))

        warehouses = result["warehouse_replenishment_summary"]
        self.assertGreater(len(warehouses), 0)
        for wh in warehouses:
            self.assertIn("warehouse_id", wh)
            self.assertIn("capacity_feasible", wh)
            self.assertIn("incomplete_quantity_items", wh)


if __name__ == "__main__":
    unittest.main()
