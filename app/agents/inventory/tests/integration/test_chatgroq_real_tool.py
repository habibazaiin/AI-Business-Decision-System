
import json
import unittest

from langchain_core.messages import SystemMessage, HumanMessage

from app.agents.inventory.config.llm import get_llm
from app.agents.inventory.graph import SYSTEM_PROMPT

from app.agents.inventory.tools.stock_level_tools import (
    create_stock_level_monitoring_tool
)
from app.agents.inventory.tools.stockout_detection_tools import (
    create_stockout_detection_tool
)
from app.agents.inventory.tools.overstock_detection_tools import (
    create_overstock_detection_tool
)
from app.agents.inventory.tools.inventory_turnover_tools import (
    create_inventory_turnover_analysis_tool
)
from app.agents.inventory.tools.reorder_point_tools import (
    create_reorder_point_monitoring_tool
)
from app.agents.inventory.tools.inventory_risk_tools import (
    create_inventory_risk_assessment_tool
)
from app.agents.inventory.tools.warehouse_capacity_tools import (
    create_warehouse_capacity_analysis_tool
)
from app.agents.inventory.tools.replenishment_requirement_tools import (
    create_replenishment_requirement_analysis_tool
)

from app.contracts.agent_input import AgentInput


class TestChatGroqRealTool(unittest.TestCase):

    def _get_all_tools(self):
        return [
            create_stock_level_monitoring_tool(),
            create_stockout_detection_tool(),
            create_overstock_detection_tool(),
            create_inventory_turnover_analysis_tool(),
            create_reorder_point_monitoring_tool(),
            create_inventory_risk_assessment_tool(),
            create_warehouse_capacity_analysis_tool(),
            create_replenishment_requirement_analysis_tool(),
        ]

    def test_real_stock_tool_call(self):

        llm = get_llm()

        llm_with_tools = llm.bind_tools(self._get_all_tools())

        agent_input = AgentInput(
            request_id="REQ_TEST_001",
            task_id="TASK_TEST_001",
            task_type="stock_level_monitoring",
            task_description="Retrieve latest stock levels.",
            user_request="Show current stock levels.",
            objective="Monitor inventory levels.",
            agent_name="inventory_agent"
        )

        task_payload = agent_input.model_dump(mode="json")

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=json.dumps(task_payload, ensure_ascii=False)
            )
        ]

        response = llm_with_tools.invoke(messages)

        self.assertTrue(
            response.tool_calls,
            "LLM did not select a tool."
        )

        selected_tool = response.tool_calls[0]["name"]

        self.assertEqual(
            selected_tool,
            "stock_level_monitoring_tool"
        )

        print("\nStock Level Tool Calling successful!")
        print("Selected tool:", selected_tool)

    def test_real_stockout_tool_call(self):

        llm = get_llm()

        llm_with_tools = llm.bind_tools(self._get_all_tools())

        agent_input = AgentInput(
            request_id="REQ_TEST_STOCKOUT",
            task_id="TASK_TEST_STOCKOUT",
            task_type="stockout_detection",
            task_description=(
                "Detect products that are currently out of stock "
                "or at risk of stockout before incoming shipments arrive."
            ),
            user_request=(
                "Identify current and potential stockout risks "
                "across all products and warehouses."
            ),
            objective="Detect inventory stockout risks.",
            agent_name="inventory_agent"
        )

        task_payload = agent_input.model_dump(mode="json")

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=json.dumps(task_payload, ensure_ascii=False)
            )
        ]

        response = llm_with_tools.invoke(messages)

        self.assertTrue(
            response.tool_calls,
            "LLM did not select a tool."
        )

        selected_tool = response.tool_calls[0]["name"]

        self.assertEqual(
            selected_tool,
            "stockout_detection_tool",
            f"Expected stockout_detection_tool, got {selected_tool}"
        )

        print("\nStockout Detection Tool Calling successful!")
        print("Selected tool:", selected_tool)
        print("Arguments:", response.tool_calls[0]["args"])

    def test_real_overstock_tool_call(self):

        llm = get_llm()

        llm_with_tools = llm.bind_tools(self._get_all_tools())

        agent_input = AgentInput(
            request_id="REQ_TEST_OVERSTOCK",
            task_id="TASK_TEST_OVERSTOCK",
            task_type="overstock_detection",
            task_description=(
                "Detect products with excess inventory based on "
                "target stock levels and days of supply."
            ),
            user_request=(
                "Identify overstocked products across all "
                "products and warehouses."
            ),
            objective="Detect inventory overstock.",
            agent_name="inventory_agent"
        )

        task_payload = agent_input.model_dump(mode="json")

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=json.dumps(task_payload, ensure_ascii=False)
            )
        ]

        response = llm_with_tools.invoke(messages)

        self.assertTrue(
            response.tool_calls,
            "LLM did not select a tool."
        )

        selected_tool = response.tool_calls[0]["name"]

        self.assertEqual(
            selected_tool,
            "overstock_detection_tool",
            f"Expected overstock_detection_tool, got {selected_tool}"
        )

        print("\nOverstock Detection Tool Calling successful!")
        print("Selected tool:", selected_tool)
        print("Arguments:", response.tool_calls[0]["args"])

    def test_real_turnover_tool_call(self):

        llm = get_llm()

        llm_with_tools = llm.bind_tools(self._get_all_tools())

        agent_input = AgentInput(
            request_id="REQ_TEST_TURNOVER",
            task_id="TASK_TEST_TURNOVER",
            task_type="inventory_turnover_analysis",
            task_description=(
                "Analyze unit-based inventory turnover and days "
                "inventory outstanding across all products and warehouses."
            ),
            user_request=(
                "Evaluate inventory turnover rates across all "
                "products and warehouses."
            ),
            objective="Analyze inventory turnover efficiency.",
            agent_name="inventory_agent"
        )

        task_payload = agent_input.model_dump(mode="json")

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=json.dumps(task_payload, ensure_ascii=False)
            )
        ]

        response = llm_with_tools.invoke(messages)

        self.assertTrue(
            response.tool_calls,
            "LLM did not select a tool."
        )

        selected_tool = response.tool_calls[0]["name"]

        self.assertEqual(
            selected_tool,
            "inventory_turnover_analysis_tool",
            f"Expected inventory_turnover_analysis_tool, got {selected_tool}"
        )

        print("\nInventory Turnover Analysis Tool Calling successful!")
        print("Selected tool:", selected_tool)
        print("Arguments:", response.tool_calls[0]["args"])

    def test_real_reorder_point_tool_call(self):

        llm = get_llm()

        llm_with_tools = llm.bind_tools(self._get_all_tools())

        agent_input = AgentInput(
            request_id="REQ_TEST_REORDER",
            task_id="TASK_TEST_REORDER",
            task_type="reorder_point_monitoring",
            task_description=(
                "Monitor inventory against demand-based reorder points "
                "and preventive reorder thresholds across all products "
                "and warehouses."
            ),
            user_request=(
                "Check which products have reached their reorder point "
                "or need preventive reordering."
            ),
            objective="Monitor inventory reorder points.",
            agent_name="inventory_agent"
        )

        task_payload = agent_input.model_dump(mode="json")

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=json.dumps(task_payload, ensure_ascii=False)
            )
        ]

        response = llm_with_tools.invoke(messages)

        self.assertTrue(
            response.tool_calls,
            "LLM did not select a tool."
        )

        selected_tool = response.tool_calls[0]["name"]

        self.assertEqual(
            selected_tool,
            "reorder_point_monitoring_tool",
            f"Expected reorder_point_monitoring_tool, got {selected_tool}"
        )

        print("\nReorder Point Monitoring Tool Calling successful!")
        print("Selected tool:", selected_tool)
        print("Arguments:", response.tool_calls[0]["args"])

    def test_real_risk_assessment_tool_call(self):

        llm = get_llm()

        llm_with_tools = llm.bind_tools(self._get_all_tools())

        agent_input = AgentInput(
            request_id="REQ_TEST_RISK",
            task_id="TASK_TEST_RISK",
            task_type="inventory_risk_assessment",
            task_description=(
                "Perform a multi-dimensional inventory risk assessment "
                "across all products and warehouses."
            ),
            user_request=(
                "Assess overall inventory risks including stockout, "
                "overstock, demand uncertainty, supplier dependency, "
                "and warehouse capacity."
            ),
            objective="Assess inventory operational risks.",
            agent_name="inventory_agent"
        )

        task_payload = agent_input.model_dump(mode="json")

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=json.dumps(task_payload, ensure_ascii=False)
            )
        ]

        response = llm_with_tools.invoke(messages)

        self.assertTrue(
            response.tool_calls,
            "LLM did not select a tool."
        )

        selected_tool = response.tool_calls[0]["name"]

        self.assertEqual(
            selected_tool,
            "inventory_risk_assessment_tool",
            f"Expected inventory_risk_assessment_tool, got {selected_tool}"
        )

        print("\nInventory Risk Assessment Tool Calling successful!")
        print("Selected tool:", selected_tool)
        print("Arguments:", response.tool_calls[0]["args"])

    def test_real_warehouse_capacity_tool_call(self):

        llm = get_llm()

        llm_with_tools = llm.bind_tools(self._get_all_tools())

        agent_input = AgentInput(
            request_id="REQ_TEST_CAPACITY",
            task_id="TASK_TEST_CAPACITY",
            task_type="warehouse_capacity_analysis",
            task_description=(
                "Analyze physical storage capacity utilization and "
                "incoming shipment impact across all warehouses."
            ),
            user_request=(
                "Check warehouse storage utilization and capacity "
                "constraints across all warehouses."
            ),
            objective="Analyze warehouse capacity utilization.",
            agent_name="inventory_agent"
        )

        task_payload = agent_input.model_dump(mode="json")

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=json.dumps(task_payload, ensure_ascii=False)
            )
        ]

        response = llm_with_tools.invoke(messages)

        self.assertTrue(
            response.tool_calls,
            "LLM did not select a tool."
        )

        selected_tool = response.tool_calls[0]["name"]

        self.assertEqual(
            selected_tool,
            "warehouse_capacity_analysis_tool",
            f"Expected warehouse_capacity_analysis_tool, got {selected_tool}"
        )

        print("\nWarehouse Capacity Analysis Tool Calling successful!")
        print("Selected tool:", selected_tool)
        print("Arguments:", response.tool_calls[0]["args"])

    def test_real_replenishment_requirement_tool_call(self):

        llm = get_llm()

        llm_with_tools = llm.bind_tools(self._get_all_tools())

        agent_input = AgentInput(
            request_id="REQ_TEST_REPLENISHMENT",
            task_id="TASK_TEST_REPLENISHMENT",
            task_type="replenishment_requirement_analysis",
            task_description=(
                "Calculate replenishment quantities, estimated costs, "
                "and warehouse capacity feasibility across all products "
                "and warehouses."
            ),
            user_request=(
                "Calculate replenishment requirements and needed "
                "quantities across all products and warehouses."
            ),
            objective="Analyze replenishment requirements.",
            agent_name="inventory_agent"
        )

        task_payload = agent_input.model_dump(mode="json")

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=json.dumps(task_payload, ensure_ascii=False)
            )
        ]

        response = llm_with_tools.invoke(messages)

        self.assertTrue(
            response.tool_calls,
            "LLM did not select a tool."
        )

        selected_tool = response.tool_calls[0]["name"]

        self.assertEqual(
            selected_tool,
            "replenishment_requirement_analysis_tool",
            f"Expected replenishment_requirement_analysis_tool, got {selected_tool}"
        )

        print("\nReplenishment Requirement Analysis Tool Calling successful!")
        print("Selected tool:", selected_tool)
        print("Arguments:", response.tool_calls[0]["args"])


if __name__ == "__main__":
    unittest.main()
