
import json
import unittest
from unittest.mock import Mock

from langchain_core.messages import ToolMessage

from app.agents.inventory.agent import InventoryAgent
from app.agents.inventory.tests.contract_assertions import (
    assert_valid_agent_output,
)
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import (
    AgentOutput,
    Finding,
    Recommendation,
)


class TestInventoryAgent(unittest.TestCase):

    def setUp(self):
        self.mock_graph = Mock()
        self.agent = InventoryAgent(graph=self.mock_graph)

        self.agent_input = AgentInput(
            request_id="REQ_001",
            task_id="TASK_001",
            task_type="stock_level_monitoring",
            task_description="Retrieve current stock levels",
            user_request="Show available stock",
            objective="Monitor inventory levels",
            context={},
            data_references=[],
            constraints={},
            agent_name="inventory_agent"
        )

    def create_tool_message(
        self,
        name="stock_level_monitoring_tool",
        content=None
    ):
        if content is None:
            content = {
                "record_count": 1,
                "stock_levels": [
                    {
                        "product_id": "PROD_001",
                        "warehouse_id": "WH_CAI",
                        "on_hand_quantity": 100,
                        "reserved_quantity": 20,
                        "available_quantity": 80
                    }
                ]
            }

        return ToolMessage(
            content=json.dumps(content),
            tool_call_id="call_001",
            name=name
        )

    def test_successful_stock_level_execution(self):
        tool_message = self.create_tool_message()

        self.mock_graph.invoke.return_value = {
            "messages": [tool_message]
        }

        result = self.agent.run(self.agent_input)

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="completed",
        )

        self.assertEqual(result.data["record_count"], 1)
        self.assertEqual(result.metrics["record_count"], 1)

        self.assertEqual(
            result.data["stock_levels"][0]["available_quantity"],
            80
        )

    def test_successful_stockout_detection_execution(self):
        self.agent_input.task_type = "stockout_detection"
        self.agent_input.task_description = (
            "Detect current and potential stockout risks."
        )
        self.agent_input.user_request = (
            "Identify products at risk of stockout."
        )
        self.agent_input.objective = (
            "Detect current and potential stockouts."
        )

        stockout_data = {
            "record_count": 1,
            "stockout_results": [
                {
                    "product_id": "PROD_001",
                    "warehouse_id": "WH_CAI",
                    "available_quantity": 10,
                    "average_daily_demand": 5.0,
                    "days_of_inventory_remaining": 2.0,
                    "status": "at_risk"
                }
            ]
        }

        tool_message = self.create_tool_message(
            name="stockout_detection_tool",
            content=stockout_data
        )

        self.mock_graph.invoke.return_value = {
            "messages": [tool_message]
        }

        result = self.agent.run(self.agent_input)

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="completed",
        )

        # Returned stockout data
        self.assertIn("stockout_results", result.data)
        self.assertEqual(result.data["record_count"], 1)
        self.assertEqual(len(result.data["stockout_results"]), 1)
        self.assertEqual(
            result.data["stockout_results"][0]["status"],
            "at_risk"
        )

        # Metrics
        self.assertEqual(result.metrics["record_count"], 1)

        # Correct capability summary
        self.assertIn("Stockout detection", result.summary)

        # No errors
        self.assertEqual(result.errors, [])

    def test_successful_overstock_detection_execution(self):
        self.agent_input.task_type = "overstock_detection"
        self.agent_input.task_description = (
            "Detect excess inventory across products and warehouses."
        )
        self.agent_input.user_request = (
            "Identify overstocked products."
        )
        self.agent_input.objective = (
            "Detect inventory overstock."
        )

        overstock_data = {
            "record_count": 1,
            "overstock_results": [
                {
                    "product_id": "PROD_001",
                    "warehouse_id": "WH_CAI",
                    "available_quantity": 250,
                    "target_stock_level": 200,
                    "excess_over_target": 50,
                    "average_daily_demand": 1.5,
                    "days_of_supply": 166.67,
                    "status": "overstock",
                    "overstock_reason": "both",
                }
            ]
        }

        tool_message = self.create_tool_message(
            name="overstock_detection_tool",
            content=overstock_data
        )

        self.mock_graph.invoke.return_value = {
            "messages": [tool_message]
        }

        result = self.agent.run(self.agent_input)

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="completed",
        )

        self.assertIn("overstock_results", result.data)
        self.assertEqual(result.data["record_count"], 1)
        self.assertEqual(len(result.data["overstock_results"]), 1)
        self.assertEqual(
            result.data["overstock_results"][0]["status"],
            "overstock"
        )
        self.assertEqual(
            result.data["overstock_results"][0]["overstock_reason"],
            "both"
        )

        self.assertEqual(result.metrics["record_count"], 1)
        self.assertIn("Overstock detection", result.summary)
        self.assertEqual(result.errors, [])

    def test_successful_inventory_turnover_analysis_execution(self):
        self.agent_input.task_type = "inventory_turnover_analysis"
        self.agent_input.task_description = (
            "Analyze inventory turnover across products and warehouses."
        )
        self.agent_input.user_request = (
            "Analyze inventory turnover rates."
        )
        self.agent_input.objective = (
            "Evaluate inventory turnover efficiency."
        )

        turnover_data = {
            "record_count": 1,
            "turnover_results": [
                {
                    "product_id": "PROD_001",
                    "warehouse_id": "WH_CAI",
                    "as_of_date": "2026-12-13",
                    "analysis_period_days": 30,
                    "snapshot_days_count": 30,
                    "average_inventory": 100.0,
                    "units_sold": 60,
                    "period_turnover_ratio": 0.6,
                    "annualized_turnover_ratio": 7.3,
                    "days_inventory_outstanding": 50.0,
                    "status": "healthy",
                    "insufficient_data_reason": None,
                }
            ]
        }

        tool_message = self.create_tool_message(
            name="inventory_turnover_analysis_tool",
            content=turnover_data
        )

        self.mock_graph.invoke.return_value = {
            "messages": [tool_message]
        }

        result = self.agent.run(self.agent_input)

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="completed",
        )

        self.assertIn("turnover_results", result.data)
        self.assertEqual(result.data["record_count"], 1)
        self.assertEqual(len(result.data["turnover_results"]), 1)
        self.assertEqual(
            result.data["turnover_results"][0]["status"],
            "healthy"
        )
        self.assertIsNone(
            result.data["turnover_results"][0]["insufficient_data_reason"]
        )

        self.assertEqual(result.metrics["record_count"], 1)
        self.assertIn("Inventory turnover analysis", result.summary)
        self.assertEqual(result.errors, [])

    def test_successful_reorder_point_monitoring_execution(self):
        self.agent_input.task_type = "reorder_point_monitoring"
        self.agent_input.task_description = (
            "Monitor inventory reorder points across products and warehouses."
        )
        self.agent_input.user_request = (
            "Identify products that need preventive or demand-based reordering."
        )
        self.agent_input.objective = (
            "Monitor reorder points."
        )

        reorder_data = {
            "record_count": 1,
            "reorder_results": [
                {
                    "product_id": "PROD_001",
                    "warehouse_id": "WH_CAI",
                    "as_of_date": "2026-12-13",
                    "available_quantity": 55,
                    "incoming_quantity": 0,
                    "inventory_position": 55,
                    "demand_classification": "fast_moving",
                    "calculated_reorder_point": 35.0,
                    "preventive_reorder_threshold": 60.0,
                    "effective_reorder_point": 60.0,
                    "status": "preventive_reorder",
                    "insufficient_data_reason": None,
                }
            ]
        }

        tool_message = self.create_tool_message(
            name="reorder_point_monitoring_tool",
            content=reorder_data
        )

        self.mock_graph.invoke.return_value = {
            "messages": [tool_message]
        }

        result = self.agent.run(self.agent_input)

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="completed",
        )

        self.assertIn("reorder_results", result.data)
        self.assertEqual(result.data["record_count"], 1)
        self.assertEqual(len(result.data["reorder_results"]), 1)
        self.assertEqual(
            result.data["reorder_results"][0]["status"],
            "preventive_reorder"
        )

        self.assertEqual(result.metrics["record_count"], 1)
        self.assertIn("Reorder point monitoring", result.summary)
        self.assertEqual(result.errors, [])

    def test_successful_inventory_risk_assessment_execution_standard_contract(self):
        self.agent_input.task_type = "inventory_risk_assessment"
        self.agent_input.task_description = (
            "Perform a structured inventory risk assessment."
        )
        self.agent_input.user_request = (
            "Assess inventory risks across products and warehouses."
        )
        self.agent_input.objective = (
            "Identify inventory risks."
        )

        risk_payload = {
            "record_count": 2,
            "risk_assessment_period_days": 30,
            "risk_results": [
                {
                    "product_id": "PROD_008",
                    "warehouse_id": "WH_ALX",
                    "as_of_date": "2026-12-13",
                    "available_quantity": 241,
                    "stockout_risk_score": 0,
                    "overstock_risk_score": 90,
                    "demand_uncertainty_score": 35,
                    "supplier_dependency_score": 0,
                    "warehouse_capacity_score": 0,
                    "weighted_risk_score": 30.83,
                    "overall_risk_score": 75.0,
                    "critical_dimension_detected": True,
                    "critical_floor_applied": True,
                    "status": "critical",
                    "primary_risk_driver": "overstock_risk",
                    "data_confidence": 1.0,
                    "confidence_level": "high",
                    "missing_dimensions": [],
                    "risk_factors": {},
                },
                {
                    "product_id": "PROD_099",
                    "warehouse_id": "WH_ALX",
                    "as_of_date": "2026-12-13",
                    "available_quantity": 10,
                    "stockout_risk_score": None,
                    "overstock_risk_score": None,
                    "demand_uncertainty_score": None,
                    "supplier_dependency_score": None,
                    "warehouse_capacity_score": 0,
                    "weighted_risk_score": None,
                    "overall_risk_score": None,
                    "critical_dimension_detected": False,
                    "critical_floor_applied": False,
                    "status": "insufficient_data",
                    "primary_risk_driver": None,
                    "data_confidence": 0.0,
                    "confidence_level": "low",
                    "missing_dimensions": [
                        "stockout_risk",
                        "overstock_risk",
                        "demand_uncertainty",
                        "supplier_dependency",
                    ],
                    "risk_factors": {},
                },
            ],
            "warehouse_capacity_summary": [
                {
                    "warehouse_id": "WH_ALX",
                    "warehouse_name": "Alexandria North Hub",
                    "used_volume_m3": 62.71,
                    "storage_capacity_m3": 2900.0,
                    "utilization_pct": 2.16,
                    "warehouse_capacity_score": 0,
                    "status": "low",
                    "scope": "warehouse_level",
                }
            ],
            "summary": (
                "Inventory risk assessment completed successfully. "
                "Evaluated 2 records across 1 warehouses "
                "(1 critical, 0 high, 0 medium, 0 low, 1 insufficient_data)."
            ),
            "metrics": {
                "record_count": 2,
                "critical_count": 1,
                "high_count": 0,
                "medium_count": 0,
                "low_count": 0,
                "insufficient_data_count": 1,
                "warehouses_assessed": 1,
                "high_pressure_warehouses": 0,
                "max_warehouse_utilization_pct": 2.16,
            },
            "findings": [
                {
                    "title": "Critical Product Inventory Risk Detected",
                    "description": "1 product-warehouse pair is critical.",
                    "evidence": ["PROD_008 @ WH_ALX: overall=75.0"],
                }
            ],
            "risks": [
                "1 product-warehouse pair is at critical product-level risk."
            ],
            "recommendations": [
                {
                    "action": "Review critical overstock SKUs.",
                    "reason": "Excess inventory ties up working capital.",
                    "priority": "high",
                }
            ],
            "assumptions": [
                "Warehouse capacity is evaluated separately at warehouse scope."
            ],
        }

        tool_message = self.create_tool_message(
            name="inventory_risk_assessment_tool",
            content=risk_payload
        )

        self.mock_graph.invoke.return_value = {
            "messages": [tool_message]
        }

        result = self.agent.run(self.agent_input)

        # Must return exact shared AgentOutput Pydantic model with status="completed"
        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="completed",
        )

        # Structured data nested inside AgentOutput.data
        self.assertIn("risk_results", result.data)
        self.assertIn("warehouse_capacity_summary", result.data)
        self.assertEqual(result.data["record_count"], 2)
        self.assertEqual(result.data["risk_assessment_period_days"], 30)
        self.assertNotIn("findings", result.data)

        # Standard AgentOutput metadata populated cleanly
        self.assertEqual(result.metrics["record_count"], 2)
        self.assertEqual(result.metrics["critical_count"], 1)
        self.assertEqual(result.metrics["insufficient_data_count"], 1)
        self.assertEqual(len(result.findings), 1)
        self.assertIsInstance(result.findings[0], Finding)
        self.assertEqual(len(result.recommendations), 1)
        self.assertIsInstance(result.recommendations[0], Recommendation)
        self.assertEqual(len(result.risks), 1)
        self.assertEqual(len(result.assumptions), 1)
        self.assertEqual(result.errors, [])

    def test_successful_warehouse_capacity_analysis_execution_standard_contract(self):
        self.agent_input.task_type = "warehouse_capacity_analysis"
        self.agent_input.task_description = (
            "Analyze warehouse capacity utilization and incoming constraints."
        )
        self.agent_input.user_request = (
            "Evaluate storage capacity across all warehouses."
        )
        self.agent_input.objective = (
            "Analyze warehouse capacity."
        )

        capacity_payload = {
            "record_count": 2,
            "as_of_date": "2026-12-13",
            "snapshot_dates_consistent": True,
            "warehouse_results": [
                {
                    "warehouse_id": "WH_CAI",
                    "warehouse_name": "Cairo Central",
                    "region": "Cairo",
                    "as_of_date": "2026-12-13",
                    "storage_capacity_m3": 4500.0,
                    "used_volume_m3": 51.01,
                    "current_utilization_pct": 1.13,
                    "status": "underutilized",
                    "projected_status": "underutilized",
                    "incoming_breach_risk": False,
                    "current_data_complete": True,
                    "incoming_volume_complete": True,
                    "projected_data_complete": True,
                    "insufficient_data_reason": None,
                },
                {
                    "warehouse_id": "WH_INC",
                    "warehouse_name": "Incomplete Depot",
                    "region": "Delta",
                    "as_of_date": "2026-12-13",
                    "storage_capacity_m3": None,
                    "used_volume_m3": None,
                    "current_utilization_pct": None,
                    "status": "insufficient_data",
                    "projected_status": "insufficient_data",
                    "incoming_breach_risk": None,
                    "current_data_complete": False,
                    "incoming_volume_complete": True,
                    "projected_data_complete": False,
                    "insufficient_data_reason": "missing_or_invalid_capacity",
                },
            ],
            "summary": "Warehouse capacity analysis completed successfully.",
            "metrics": {
                "record_count": 2,
                "total_storage_capacity_m3": None,
                "network_utilization_pct": None,
                "incomplete_capacity_warehouses": 1,
            },
            "findings": [
                {
                    "title": "Incomplete Capacity or Product Volume Data",
                    "description": "1 warehouse has missing storage capacity.",
                    "evidence": ["WH_INC: missing_or_invalid_capacity"],
                }
            ],
            "risks": [],
            "recommendations": [
                {
                    "action": "Populate missing warehouse storage capacities.",
                    "reason": "Incomplete metadata prevents network utilization reporting.",
                    "priority": "medium",
                }
            ],
            "assumptions": [
                "Physical occupancy uses on_hand_quantity * volume_m3."
            ],
        }

        tool_message = self.create_tool_message(
            name="warehouse_capacity_analysis_tool",
            content=capacity_payload
        )

        self.mock_graph.invoke.return_value = {
            "messages": [tool_message]
        }

        result = self.agent.run(self.agent_input)

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="completed",
        )

        self.assertIn("warehouse_results", result.data)
        self.assertEqual(result.data["record_count"], 2)
        self.assertEqual(result.data["as_of_date"], "2026-12-13")
        self.assertNotIn("findings", result.data)

        self.assertEqual(result.metrics["record_count"], 2)
        self.assertIsNone(result.metrics["network_utilization_pct"])
        self.assertEqual(len(result.findings), 1)
        self.assertIsInstance(result.findings[0], Finding)
        self.assertEqual(len(result.recommendations), 1)
        self.assertIsInstance(result.recommendations[0], Recommendation)
        self.assertEqual(result.errors, [])

    def test_successful_replenishment_requirement_analysis_standard_contract(self):
        self.agent_input.task_type = "replenishment_requirement_analysis"
        self.agent_input.task_description = (
            "Calculate replenishment requirements and capacity feasibility."
        )
        self.agent_input.user_request = (
            "Calculate required replenishment quantities across warehouses."
        )
        self.agent_input.objective = (
            "Analyze replenishment requirements."
        )

        replenishment_payload = {
            "record_count": 2,
            "as_of_date": "2026-12-13",
            "analysis_period_days": 30,
            "snapshot_dates_consistent": True,
            "replenishment_results": [
                {
                    "product_id": "PROD_001",
                    "warehouse_id": "WH_CAI",
                    "snapshot_date": "2026-12-13",
                    "analysis_as_of_date": "2026-12-13",
                    "replenishment_required": True,
                    "recommended_replenishment_quantity": 200,
                    "quantity_complete": True,
                    "status": "urgent_replenishment",
                    "insufficient_data_reason": None,
                },
                {
                    "product_id": "PROD_099",
                    "warehouse_id": "WH_CAI",
                    "snapshot_date": None,
                    "analysis_as_of_date": "2026-12-13",
                    "replenishment_required": None,
                    "recommended_replenishment_quantity": None,
                    "quantity_complete": False,
                    "status": "insufficient_data",
                    "insufficient_data_reason": "missing_snapshot",
                },
            ],
            "warehouse_replenishment_summary": [
                {
                    "warehouse_id": "WH_CAI",
                    "capacity_feasible": None,
                    "incomplete_quantity_items": 1,
                }
            ],
            "summary": "Replenishment requirement analysis completed.",
            "metrics": {
                "record_count": 2,
                "items_requiring_replenishment": 1,
                "total_recommended_units": None,
                "incomplete_quantity_items": 1,
            },
            "findings": [
                {
                    "title": "Urgent Replenishment Requirements Identified",
                    "description": "1 item requires urgent replenishment.",
                    "evidence": ["PROD_001 @ WH_CAI: qty=200"],
                }
            ],
            "risks": ["1 SKU-warehouse pair faces immediate stockout risk."],
            "recommendations": [
                {
                    "action": "Forward urgent replenishment to optimization.",
                    "reason": "Stock breached safety stock.",
                    "priority": "high",
                }
            ],
            "assumptions": [
                "InventoryAgent does not create purchase orders."
            ],
        }

        tool_message = self.create_tool_message(
            name="replenishment_requirement_analysis_tool",
            content=replenishment_payload
        )

        self.mock_graph.invoke.return_value = {
            "messages": [tool_message]
        }

        result = self.agent.run(self.agent_input)

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="completed",
        )

        self.assertIn("replenishment_results", result.data)
        self.assertIn("warehouse_replenishment_summary", result.data)
        self.assertEqual(result.data["record_count"], 2)
        self.assertNotIn("findings", result.data)

        self.assertEqual(result.metrics["record_count"], 2)
        self.assertIsNone(result.metrics["total_recommended_units"])
        self.assertEqual(result.metrics["incomplete_quantity_items"], 1)
        self.assertEqual(len(result.findings), 1)
        self.assertIsInstance(result.findings[0], Finding)
        self.assertEqual(len(result.recommendations), 1)
        self.assertIsInstance(result.recommendations[0], Recommendation)
        self.assertEqual(result.errors, [])

    def test_agent_passes_input_to_graph(self):
        self.mock_graph.invoke.return_value = {
            "messages": [
                self.create_tool_message()
            ]
        }

        self.agent.run(self.agent_input)

        self.mock_graph.invoke.assert_called_once_with({
            "agent_input": self.agent_input,
            "messages": []
        })

    def test_no_tool_execution(self):
        self.mock_graph.invoke.return_value = {
            "messages": []
        }

        result = self.agent.run(self.agent_input)

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="partial",
            expected_error_code="CAPABILITY_NOT_EXECUTED",
            check_sensitive_leakage=True,
        )

    def test_unsupported_capability(self):
        self.agent_input.task_type = "unknown_capability"

        self.mock_graph.invoke.return_value = {
            "messages": [
                self.create_tool_message()
            ]
        }

        result = self.agent.run(self.agent_input)

        self.mock_graph.invoke.assert_not_called()
        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="failed",
            expected_error_code="UNSUPPORTED_CAPABILITY",
            check_sensitive_leakage=True,
        )

    def test_unexpected_tool_execution(self):
        self.mock_graph.invoke.return_value = {
            "messages": [
                self.create_tool_message(
                    name="unknown_inventory_tool"
                )
            ]
        }

        result = self.agent.run(self.agent_input)

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="failed",
            expected_error_code="UNEXPECTED_TOOL_EXECUTION",
            check_sensitive_leakage=True,
        )

    def test_task_tool_mismatch(self):
        self.mock_graph.invoke.return_value = {
            "messages": [
                self.create_tool_message()
            ]
        }

        self.agent_input.task_type = "stockout_detection"

        result = self.agent.run(self.agent_input)

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="failed",
            expected_error_code="TASK_TOOL_MISMATCH",
            check_sensitive_leakage=True,
        )

    def test_graph_execution_failure(self):
        self.mock_graph.invoke.side_effect = Exception(
            "Graph execution failed"
        )

        result = self.agent.run(self.agent_input)

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_001",
            expected_task_id="TASK_001",
            expected_status="failed",
            expected_error_code="INVENTORY_AGENT_EXECUTION_FAILED",
            check_sensitive_leakage=True,
        )


if __name__ == "__main__":
    unittest.main()
