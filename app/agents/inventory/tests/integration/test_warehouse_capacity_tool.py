
import unittest
from datetime import date

from app.agents.inventory.tools.warehouse_capacity_tools import (
    create_warehouse_capacity_analysis_tool,
)


class TestWarehouseCapacityAnalysisToolIntegration(unittest.TestCase):

    def setUp(self):
        self.tool = create_warehouse_capacity_analysis_tool()

    def test_warehouse_capacity_tool_with_database(self):
        result = self.tool.invoke({})

        self.assertIsInstance(result, dict)
        self.assertIn("record_count", result)
        self.assertIn("as_of_date", result)
        self.assertIn("warehouse_results", result)
        self.assertIn("metrics", result)
        self.assertIn("findings", result)
        self.assertIn("risks", result)
        self.assertIn("recommendations", result)
        self.assertIn("assumptions", result)

        rows = result["warehouse_results"]
        self.assertIsInstance(rows, list)
        self.assertGreater(result["record_count"], 0)
        self.assertEqual(result["record_count"], len(rows))

        if result["as_of_date"] is not None:
            date.fromisoformat(result["as_of_date"])

        required_fields = {
            "warehouse_id",
            "warehouse_name",
            "region",
            "as_of_date",
            "storage_capacity_m3",
            "stocked_sku_count",
            "total_on_hand_units",
            "total_reserved_units",
            "used_volume_m3",
            "reserved_volume_m3",
            "available_capacity_m3",
            "overflow_volume_m3",
            "current_utilization_pct",
            "status",
            "incoming_units",
            "incoming_volume_m3",
            "projected_used_volume_m3",
            "projected_available_capacity_m3",
            "projected_overflow_volume_m3",
            "projected_utilization_pct",
            "projected_status",
            "incoming_breach_risk",
            "current_data_complete",
            "incoming_volume_complete",
            "projected_data_complete",
            "insufficient_data_reason",
            "top_space_consumers",
            "category_volume_breakdown",
        }

        valid_statuses = {
            "over_capacity",
            "critical",
            "high",
            "medium",
            "optimal",
            "underutilized",
            "insufficient_data",
        }

        warehouse_ids = []
        for row in rows:
            self.assertTrue(required_fields.issubset(row.keys()))
            warehouse_ids.append(row["warehouse_id"])

            if row["as_of_date"] is not None:
                date.fromisoformat(row["as_of_date"])

            self.assertIn(row["status"], valid_statuses)
            self.assertIn(row["projected_status"], valid_statuses)

            if row["projected_data_complete"]:
                self.assertIsInstance(row["incoming_breach_risk"], bool)
                self.assertGreaterEqual(
                    row["projected_used_volume_m3"],
                    row["used_volume_m3"],
                )
            else:
                self.assertIsNone(row["incoming_breach_risk"])

        self.assertEqual(len(warehouse_ids), len(set(warehouse_ids)))


if __name__ == "__main__":
    unittest.main()
