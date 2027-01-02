
import unittest

from app.agents.inventory.agent import InventoryAgent
from app.agents.inventory.tests.contract_assertions import (
    assert_valid_agent_output,
)
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentOutput


class TestInventoryAgentIntegration(unittest.TestCase):

    def setUp(self):
        self.agent = InventoryAgent()

        self.stock_level_input = AgentInput(
            request_id="REQ_INVENTORY_AGENT_001",
            task_id="TASK_INVENTORY_AGENT_001",
            task_type="stock_level_monitoring",
            task_description=(
                "Monitor current inventory stock levels "
                "across all products and warehouses."
            ),
            user_request=(
                "Retrieve the latest stock levels for all "
                "products across all warehouses."
            ),
            objective="Monitor current inventory levels.",
            context={
                "scope": "all_products_and_warehouses"
            },
            constraints={
                "use_actual_data": True,
                "do_not_invent_quantities": True
            }
        )

    def test_inventory_agent_execution(self):

        result = self.agent.run(self.stock_level_input)

        # 1-3. Shared AgentOutput contract, status, and identity validation
        assert_valid_agent_output(
            self,
            result,
            expected_request_id=self.stock_level_input.request_id,
            expected_task_id=self.stock_level_input.task_id,
            expected_status="completed",
        )

        # 4. Returned data
        self.assertIn("stock_levels", result.data)

        stock_levels = result.data["stock_levels"]

        self.assertIsInstance(stock_levels, list)
        self.assertGreater(len(stock_levels), 0)

        # 5. Validate returned records
        for row in stock_levels:

            self.assertIn("product_id", row)
            self.assertIn("warehouse_id", row)
            self.assertIn("available_quantity", row)

        # 6. Validate record count
        self.assertEqual(
            result.data["record_count"],
            len(stock_levels)
        )

        # 7. Validate metrics
        self.assertEqual(
            result.metrics["record_count"],
            len(stock_levels)
        )

        # 8. No execution errors
        self.assertFalse(result.errors)

    def test_stockout_detection_agent_execution(self):

        stockout_input = AgentInput(
            request_id="REQ_STOCKOUT_AGENT_001",
            task_id="TASK_STOCKOUT_AGENT_001",
            task_type="stockout_detection",
            task_description=(
                "Detect current and potential stockout risks "
                "before incoming shipments arrive."
            ),
            user_request=(
                "Identify current and potential stockout risks "
                "across all products and warehouses."
            ),
            objective="Detect inventory stockout risks.",
            context={
                "scope": "all_products_and_warehouses"
            },
            constraints={
                "use_actual_data": True,
                "do_not_invent_quantities": True
            }
        )

        result = self.agent.run(stockout_input)

        # 1-3. Shared AgentOutput contract, status, and identity validation
        assert_valid_agent_output(
            self,
            result,
            expected_request_id=stockout_input.request_id,
            expected_task_id=stockout_input.task_id,
            expected_status="completed",
        )

        # 4. Returned data
        self.assertIn("stockout_results", result.data)

        stockout_results = result.data["stockout_results"]

        self.assertIsInstance(stockout_results, list)
        self.assertGreater(len(stockout_results), 0)

        # 5. Validate returned records
        valid_statuses = {
            "healthy",
            "at_risk",
            "out_of_stock",
            "insufficient_data"
        }

        for row in stockout_results:

            self.assertIn("product_id", row)
            self.assertIn("warehouse_id", row)
            self.assertIn("available_quantity", row)
            self.assertIn("status", row)

            self.assertIn(
                row["status"],
                valid_statuses
            )

        # 6. Validate record count
        self.assertEqual(
            result.data["record_count"],
            len(stockout_results)
        )

        # 7. Validate metrics
        self.assertEqual(
            result.metrics["record_count"],
            len(stockout_results)
        )

        # 8. No execution errors
        self.assertFalse(result.errors)

    def test_overstock_detection_agent_execution(self):

        overstock_input = AgentInput(
            request_id="REQ_OVERSTOCK_AGENT_001",
            task_id="TASK_OVERSTOCK_AGENT_001",
            task_type="overstock_detection",
            task_description=(
                "Detect excess inventory across all products "
                "and warehouses based on target stock levels "
                "and days of supply."
            ),
            user_request=(
                "Identify overstocked products across all "
                "products and warehouses."
            ),
            objective="Detect inventory overstock.",
            context={
                "scope": "all_products_and_warehouses"
            },
            constraints={
                "use_actual_data": True,
                "do_not_invent_quantities": True
            }
        )

        result = self.agent.run(overstock_input)

        # 1-3. Shared AgentOutput contract, status, and identity validation
        assert_valid_agent_output(
            self,
            result,
            expected_request_id=overstock_input.request_id,
            expected_task_id=overstock_input.task_id,
            expected_status="completed",
        )

        # 4. Returned data
        self.assertIn("overstock_results", result.data)

        overstock_results = result.data["overstock_results"]

        self.assertIsInstance(overstock_results, list)
        self.assertGreater(len(overstock_results), 0)

        # 5. Validate returned records
        valid_statuses = {
            "overstock",
            "healthy",
            "insufficient_data",
        }
        valid_reasons = {
            "exceeds_target_stock",
            "exceeds_days_of_supply",
            "both",
            None,
        }

        for row in overstock_results:
            self.assertIn("product_id", row)
            self.assertIn("warehouse_id", row)
            self.assertIn("available_quantity", row)
            self.assertIn("target_stock_level", row)
            self.assertIn("excess_over_target", row)
            self.assertIn("average_daily_demand", row)
            self.assertIn("days_of_supply", row)
            self.assertIn("status", row)
            self.assertIn("overstock_reason", row)

            self.assertIn(row["status"], valid_statuses)
            self.assertIn(row["overstock_reason"], valid_reasons)

        # 6. Validate record count
        self.assertEqual(
            result.data["record_count"],
            len(overstock_results)
        )

        # 7. Validate metrics
        self.assertEqual(
            result.metrics["record_count"],
            len(overstock_results)
        )

        # 8. No execution errors
        self.assertFalse(result.errors)

    def test_inventory_turnover_analysis_agent_execution(self):

        turnover_input = AgentInput(
            request_id="REQ_TURNOVER_AGENT_001",
            task_id="TASK_TURNOVER_AGENT_001",
            task_type="inventory_turnover_analysis",
            task_description=(
                "Analyze unit-based inventory turnover and days "
                "inventory outstanding across all products and warehouses."
            ),
            user_request=(
                "Analyze inventory turnover efficiency across all "
                "products and warehouses."
            ),
            objective="Analyze inventory turnover.",
            context={
                "scope": "all_products_and_warehouses"
            },
            constraints={
                "use_actual_data": True,
                "do_not_invent_quantities": True
            }
        )

        result = self.agent.run(turnover_input)

        # 1-3. Shared AgentOutput contract, status, and identity validation
        assert_valid_agent_output(
            self,
            result,
            expected_request_id=turnover_input.request_id,
            expected_task_id=turnover_input.task_id,
            expected_status="completed",
        )

        # 4. Returned data
        self.assertIn("turnover_results", result.data)

        turnover_results = result.data["turnover_results"]

        self.assertIsInstance(turnover_results, list)
        self.assertGreater(len(turnover_results), 0)

        # 5. Validate returned records
        valid_statuses = {
            "fast_moving",
            "healthy",
            "slow_moving",
            "insufficient_data",
        }
        valid_reasons = {
            "missing_sales_data",
            "no_sales",
            "insufficient_snapshot_coverage",
            "zero_average_inventory",
            None,
        }

        for row in turnover_results:
            self.assertIn("product_id", row)
            self.assertIn("warehouse_id", row)
            self.assertIn("as_of_date", row)
            self.assertIn("analysis_period_days", row)
            self.assertIn("snapshot_days_count", row)
            self.assertIn("average_inventory", row)
            self.assertIn("units_sold", row)
            self.assertIn("period_turnover_ratio", row)
            self.assertIn("annualized_turnover_ratio", row)
            self.assertIn("days_inventory_outstanding", row)
            self.assertIn("status", row)
            self.assertIn("insufficient_data_reason", row)

            self.assertIn(row["status"], valid_statuses)
            self.assertIn(row["insufficient_data_reason"], valid_reasons)

        # 6. Validate record count
        self.assertEqual(
            result.data["record_count"],
            len(turnover_results)
        )

        # 7. Validate metrics
        self.assertEqual(
            result.metrics["record_count"],
            len(turnover_results)
        )

        # 8. No execution errors
        self.assertFalse(result.errors)

    def test_reorder_point_monitoring_agent_execution(self):

        reorder_input = AgentInput(
            request_id="REQ_REORDER_AGENT_001",
            task_id="TASK_REORDER_AGENT_001",
            task_type="reorder_point_monitoring",
            task_description=(
                "Monitor inventory against demand-based reorder points "
                "and preventive reorder thresholds across all products "
                "and warehouses."
            ),
            user_request=(
                "Identify products requiring preventive or demand-based "
                "reordering across all products and warehouses."
            ),
            objective="Monitor inventory reorder points.",
            context={
                "scope": "all_products_and_warehouses"
            },
            constraints={
                "use_actual_data": True,
                "do_not_invent_quantities": True
            }
        )

        result = self.agent.run(reorder_input)

        # 1-3. Shared AgentOutput contract, status, and identity validation
        assert_valid_agent_output(
            self,
            result,
            expected_request_id=reorder_input.request_id,
            expected_task_id=reorder_input.task_id,
            expected_status="completed",
        )

        # 4. Returned data
        self.assertIn("reorder_results", result.data)

        reorder_results = result.data["reorder_results"]

        self.assertIsInstance(reorder_results, list)
        self.assertGreater(len(reorder_results), 0)

        # 5. Validate returned records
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

        for row in reorder_results:
            self.assertIn("product_id", row)
            self.assertIn("warehouse_id", row)
            self.assertIn("available_quantity", row)
            self.assertIn("incoming_quantity", row)
            self.assertIn("inventory_position", row)
            self.assertIn("demand_classification", row)
            self.assertIn("lead_time_days", row)
            self.assertIn("calculated_reorder_point", row)
            self.assertIn("preventive_reorder_threshold", row)
            self.assertIn("effective_reorder_point", row)
            self.assertIn("status", row)
            self.assertIn("insufficient_data_reason", row)

            self.assertIn(row["status"], valid_statuses)
            self.assertIn(
                row["demand_classification"],
                valid_classifications,
            )

        # 6. Validate record count
        self.assertEqual(
            result.data["record_count"],
            len(reorder_results)
        )

        # 7. Validate metrics
        self.assertEqual(
            result.metrics["record_count"],
            len(reorder_results)
        )

        # 8. No execution errors
        self.assertFalse(result.errors)

    def test_inventory_risk_assessment_agent_execution(self):

        risk_input = AgentInput(
            request_id="REQ_RISK_AGENT_001",
            task_id="TASK_RISK_AGENT_001",
            task_type="inventory_risk_assessment",
            task_description=(
                "Perform a multi-dimensional inventory risk assessment "
                "across all products and warehouses."
            ),
            user_request=(
                "Assess overall inventory risks across all products "
                "and warehouses."
            ),
            objective="Assess inventory operational risks.",
            context={
                "scope": "all_products_and_warehouses"
            },
            constraints={
                "use_actual_data": True,
                "do_not_invent_quantities": True
            }
        )

        result = self.agent.run(risk_input)

        # 1-3. Exact shared AgentOutput contract, status, and identity validation
        assert_valid_agent_output(
            self,
            result,
            expected_request_id=risk_input.request_id,
            expected_task_id=risk_input.task_id,
            expected_status="completed",
        )

        # 4. Returned structured data
        self.assertIn("risk_results", result.data)
        self.assertIn("warehouse_capacity_summary", result.data)
        self.assertIn("risk_assessment_period_days", result.data)

        risk_results = result.data["risk_results"]
        warehouses = result.data["warehouse_capacity_summary"]

        self.assertIsInstance(risk_results, list)
        self.assertGreater(len(risk_results), 0)
        self.assertIsInstance(warehouses, list)
        self.assertGreater(len(warehouses), 0)

        # 5. Validate returned records
        valid_statuses = {
            "critical",
            "high",
            "medium",
            "low",
            "insufficient_data",
        }
        for row in risk_results:
            self.assertIn("product_id", row)
            self.assertIn("warehouse_id", row)
            self.assertIn("weighted_risk_score", row)
            self.assertIn("overall_risk_score", row)
            self.assertIn("critical_dimension_detected", row)
            self.assertIn("critical_floor_applied", row)
            self.assertIn("status", row)
            self.assertIn("data_confidence", row)
            self.assertIn("confidence_level", row)
            self.assertIn("missing_dimensions", row)
            self.assertNotIn("risk_level", row)
            self.assertIn(row["status"], valid_statuses)

        # 6. Validate metrics and contract fields
        self.assertEqual(result.data["record_count"], len(risk_results))
        self.assertEqual(result.metrics["record_count"], len(risk_results))
        self.assertIn("critical_count", result.metrics)
        self.assertIn("warehouses_assessed", result.metrics)
        self.assertGreater(len(result.assumptions), 0)

        # 7. No execution errors
        self.assertFalse(result.errors)

    def test_warehouse_capacity_analysis_agent_execution(self):

        capacity_input = AgentInput(
            request_id="REQ_CAPACITY_AGENT_001",
            task_id="TASK_CAPACITY_AGENT_001",
            task_type="warehouse_capacity_analysis",
            task_description=(
                "Analyze physical storage capacity utilization and "
                "incoming shipment constraints across all warehouses."
            ),
            user_request=(
                "Evaluate warehouse storage capacity utilization "
                "across all warehouses."
            ),
            objective="Analyze warehouse capacity.",
            context={
                "scope": "all_warehouses"
            },
            constraints={
                "use_actual_data": True,
                "do_not_invent_quantities": True
            }
        )

        result = self.agent.run(capacity_input)

        # 1-3. Exact shared AgentOutput contract, status, and identity validation
        assert_valid_agent_output(
            self,
            result,
            expected_request_id=capacity_input.request_id,
            expected_task_id=capacity_input.task_id,
            expected_status="completed",
        )

        # 4. Returned structured data
        self.assertIn("warehouse_results", result.data)
        self.assertIn("as_of_date", result.data)
        self.assertIn("snapshot_dates_consistent", result.data)

        warehouse_results = result.data["warehouse_results"]
        self.assertIsInstance(warehouse_results, list)
        self.assertGreater(len(warehouse_results), 0)

        # 5. Validate returned warehouse records
        valid_statuses = {
            "over_capacity",
            "critical",
            "high",
            "medium",
            "optimal",
            "underutilized",
            "insufficient_data",
        }
        for row in warehouse_results:
            self.assertIn("warehouse_id", row)
            self.assertIn("used_volume_m3", row)
            self.assertIn("storage_capacity_m3", row)
            self.assertIn("current_utilization_pct", row)
            self.assertIn("projected_utilization_pct", row)
            self.assertIn("incoming_breach_risk", row)
            self.assertIn("current_data_complete", row)
            self.assertIn("incoming_volume_complete", row)
            self.assertIn("projected_data_complete", row)
            self.assertIn("insufficient_data_reason", row)
            self.assertIn(row["status"], valid_statuses)
            self.assertIn(row["projected_status"], valid_statuses)

        # 6. Validate metrics and contract fields
        self.assertEqual(result.data["record_count"], len(warehouse_results))
        self.assertEqual(result.metrics["record_count"], len(warehouse_results))
        self.assertIn("network_utilization_pct", result.metrics)
        self.assertIn("incomplete_capacity_warehouses", result.metrics)
        self.assertGreater(len(result.assumptions), 0)

        # 7. No execution errors
        self.assertFalse(result.errors)

    def test_replenishment_requirement_analysis_agent_execution(self):

        replenishment_input = AgentInput(
            request_id="REQ_REPLENISHMENT_AGENT_001",
            task_id="TASK_REPLENISHMENT_AGENT_001",
            task_type="replenishment_requirement_analysis",
            task_description=(
                "Calculate replenishment requirements, estimated costs, "
                "required storage volumes, and warehouse capacity "
                "feasibility across all products and warehouses."
            ),
            user_request=(
                "Calculate replenishment requirements and needed "
                "quantities across all products and warehouses."
            ),
            objective="Analyze replenishment requirements.",
            context={
                "scope": "all_products_and_warehouses"
            },
            constraints={
                "use_actual_data": True,
                "do_not_invent_quantities": True
            }
        )

        result = self.agent.run(replenishment_input)

        # 1-3. Exact shared AgentOutput contract, status, and identity validation
        assert_valid_agent_output(
            self,
            result,
            expected_request_id=replenishment_input.request_id,
            expected_task_id=replenishment_input.task_id,
            expected_status="completed",
        )

        # 4. Returned structured data
        self.assertIn("replenishment_results", result.data)
        self.assertIn("warehouse_replenishment_summary", result.data)
        self.assertIn("as_of_date", result.data)

        replenishment_results = result.data["replenishment_results"]
        warehouses = result.data["warehouse_replenishment_summary"]

        self.assertIsInstance(replenishment_results, list)
        self.assertGreater(len(replenishment_results), 0)
        self.assertIsInstance(warehouses, list)
        self.assertGreater(len(warehouses), 0)

        # 5. Validate returned records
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
        for row in replenishment_results:
            self.assertIn("product_id", row)
            self.assertIn("warehouse_id", row)
            self.assertIn("snapshot_date", row)
            self.assertIn("analysis_as_of_date", row)
            self.assertIn("replenishment_required", row)
            self.assertIn("recommended_replenishment_quantity", row)
            self.assertIn("quantity_complete", row)
            self.assertIn("status", row)
            self.assertIn("insufficient_data_reason", row)
            self.assertIn(row["status"], valid_statuses)

        # 6. Validate metrics and contract fields
        self.assertEqual(
            result.data["record_count"],
            len(replenishment_results),
        )
        self.assertEqual(
            result.metrics["record_count"],
            len(replenishment_results),
        )
        self.assertIn("incomplete_quantity_items", result.metrics)
        self.assertIn("total_recommended_units", result.metrics)
        self.assertGreater(len(result.assumptions), 0)

        # 7. No execution errors
        self.assertFalse(result.errors)


if __name__ == "__main__":
    unittest.main()
