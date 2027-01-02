
import unittest
from unittest.mock import Mock

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage
)
from langchain_core.tools import tool

from app.agents.inventory.graph import build_inventory_graph
from app.contracts.agent_input import AgentInput


class FakeLLM:

    def __init__(self, responses):
        self.responses = list(responses)
        self.invocations = []
        self.bound_tools = []

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages):
        self.invocations.append(messages)

        if not self.responses:
            raise RuntimeError("No fake LLM response available.")

        return self.responses.pop(0)


class TestInventoryGraph(unittest.TestCase):

    def create_agent_input(self, task_type):
        return AgentInput(
            request_id="REQ_001",
            task_id="TASK_001",
            task_type=task_type,
            task_description="Test inventory task",
            user_request="Retrieve inventory information",
            objective="Test inventory monitoring",
            context={},
            data_references=[],
            constraints={},
            agent_name="inventory_agent"
        )

    def test_agent_input_is_sent_to_llm(self):

        fake_llm = FakeLLM([
            AIMessage(content="Capability is not implemented yet.")
        ])

        @tool("test_stock_tool")
        def test_stock_tool() -> str:
            """Retrieve test stock information."""
            return "test data"

        graph = build_inventory_graph(
            llm=fake_llm,
            tools=[test_stock_tool]
        )

        agent_input = self.create_agent_input(
            "stock_level_monitoring"
        )

        graph.invoke({
            "agent_input": agent_input,
            "messages": []
        })

        self.assertEqual(len(fake_llm.invocations), 1)

        messages = fake_llm.invocations[0]

        human_message = next(
            message
            for message in messages
            if isinstance(message, HumanMessage)
        )

        self.assertIn(
            '"task_type": "stock_level_monitoring"',
            human_message.content
        )

        self.assertIn(
            '"objective": "Test inventory monitoring"',
            human_message.content
        )

    def test_tool_is_executed_and_graph_ends(self):

        mock_function = Mock(
            return_value="Stock data retrieved"
        )

        @tool("test_stock_tool")
        def test_stock_tool() -> str:
            """Retrieve stock information for testing."""
            return mock_function()

        fake_llm = FakeLLM([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "test_stock_tool",
                        "args": {},
                        "id": "call_001",
                        "type": "tool_call"
                    }
                ]
            )
        ])

        graph = build_inventory_graph(
            llm=fake_llm,
            tools=[test_stock_tool]
        )

        agent_input = self.create_agent_input(
            "stock_level_monitoring"
        )

        result = graph.invoke({
            "agent_input": agent_input,
            "messages": []
        })

        mock_function.assert_called_once()

        self.assertEqual(len(fake_llm.invocations), 1)

        tool_messages = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        ]

        self.assertEqual(len(tool_messages), 1)

        self.assertEqual(
            tool_messages[0].content,
            "Stock data retrieved"
        )

        self.assertEqual(
            result["messages"][-1].name,
            "test_stock_tool"
        )

    def test_graph_finishes_without_tool_call(self):

        fake_llm = FakeLLM([
            AIMessage(
                content="This capability is not implemented yet."
            )
        ])

        @tool("test_stock_tool")
        def test_stock_tool() -> str:
            """Retrieve test stock information."""
            return "test data"

        graph = build_inventory_graph(
            llm=fake_llm,
            tools=[test_stock_tool]
        )

        agent_input = self.create_agent_input(
            "stockout_detection"
        )

        result = graph.invoke({
            "agent_input": agent_input,
            "messages": []
        })

        self.assertEqual(len(fake_llm.invocations), 1)

        self.assertEqual(
            result["messages"][-1].content,
            "This capability is not implemented yet."
        )

    def test_both_inventory_tools_are_registered_by_default(self):

        fake_llm = FakeLLM([
            AIMessage(content="Test response")
        ])

        build_inventory_graph(llm=fake_llm)

        registered_tool_names = {
            registered_tool.name
            for registered_tool in fake_llm.bound_tools
        }

        self.assertEqual(
            registered_tool_names,
            {
                "stock_level_monitoring_tool",
                "stockout_detection_tool",
                "overstock_detection_tool",
                "inventory_turnover_analysis_tool",
                "reorder_point_monitoring_tool",
                "inventory_risk_assessment_tool",
                "warehouse_capacity_analysis_tool",
                "replenishment_requirement_analysis_tool",
            }
        )

    def test_stockout_detection_tool_is_selected_and_executed(self):

        mock_function = Mock(
            return_value="Stockout detection completed"
        )

        @tool("stock_level_monitoring_tool")
        def stock_level_monitoring_tool() -> str:
            """Retrieve current stock levels."""
            return "Stock levels"

        @tool("stockout_detection_tool")
        def stockout_detection_tool() -> str:
            """Detect current and potential stockouts."""
            return mock_function()

        fake_llm = FakeLLM([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "stockout_detection_tool",
                        "args": {},
                        "id": "call_stockout_001",
                        "type": "tool_call"
                    }
                ]
            )
        ])

        graph = build_inventory_graph(
            llm=fake_llm,
            tools=[
                stock_level_monitoring_tool,
                stockout_detection_tool
            ]
        )

        agent_input = self.create_agent_input(
            "stockout_detection"
        )

        result = graph.invoke({
            "agent_input": agent_input,
            "messages": []
        })

        mock_function.assert_called_once()

        tool_messages = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        ]

        self.assertEqual(len(tool_messages), 1)

        self.assertEqual(
            tool_messages[0].name,
            "stockout_detection_tool"
        )

        self.assertEqual(
            tool_messages[0].content,
            "Stockout detection completed"
        )

    def test_overstock_detection_tool_is_selected_and_executed(self):

        mock_function = Mock(
            return_value="Overstock detection completed"
        )

        @tool("stock_level_monitoring_tool")
        def stock_level_monitoring_tool() -> str:
            """Retrieve current stock levels."""
            return "Stock levels"

        @tool("stockout_detection_tool")
        def stockout_detection_tool() -> str:
            """Detect current and potential stockouts."""
            return "Stockout detection"

        @tool("overstock_detection_tool")
        def overstock_detection_tool() -> str:
            """Detect excess inventory."""
            return mock_function()

        fake_llm = FakeLLM([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "overstock_detection_tool",
                        "args": {},
                        "id": "call_overstock_001",
                        "type": "tool_call"
                    }
                ]
            )
        ])

        graph = build_inventory_graph(
            llm=fake_llm,
            tools=[
                stock_level_monitoring_tool,
                stockout_detection_tool,
                overstock_detection_tool,
            ]
        )

        agent_input = self.create_agent_input(
            "overstock_detection"
        )

        result = graph.invoke({
            "agent_input": agent_input,
            "messages": []
        })

        mock_function.assert_called_once()

        tool_messages = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        ]

        self.assertEqual(len(tool_messages), 1)

        self.assertEqual(
            tool_messages[0].name,
            "overstock_detection_tool"
        )

        self.assertEqual(
            tool_messages[0].content,
            "Overstock detection completed"
        )

    def test_inventory_turnover_analysis_tool_is_selected_and_executed(self):

        mock_function = Mock(
            return_value="Inventory turnover analysis completed"
        )

        @tool("stock_level_monitoring_tool")
        def stock_level_monitoring_tool() -> str:
            """Retrieve current stock levels."""
            return "Stock levels"

        @tool("stockout_detection_tool")
        def stockout_detection_tool() -> str:
            """Detect current and potential stockouts."""
            return "Stockout detection"

        @tool("overstock_detection_tool")
        def overstock_detection_tool() -> str:
            """Detect excess inventory."""
            return "Overstock detection"

        @tool("inventory_turnover_analysis_tool")
        def inventory_turnover_analysis_tool() -> str:
            """Analyze inventory turnover."""
            return mock_function()

        fake_llm = FakeLLM([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "inventory_turnover_analysis_tool",
                        "args": {},
                        "id": "call_turnover_001",
                        "type": "tool_call"
                    }
                ]
            )
        ])

        graph = build_inventory_graph(
            llm=fake_llm,
            tools=[
                stock_level_monitoring_tool,
                stockout_detection_tool,
                overstock_detection_tool,
                inventory_turnover_analysis_tool,
            ]
        )

        agent_input = self.create_agent_input(
            "inventory_turnover_analysis"
        )

        result = graph.invoke({
            "agent_input": agent_input,
            "messages": []
        })

        mock_function.assert_called_once()

        tool_messages = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        ]

        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(
            tool_messages[0].name,
            "inventory_turnover_analysis_tool"
        )
        self.assertEqual(
            tool_messages[0].content,
            "Inventory turnover analysis completed"
        )

    def test_reorder_point_monitoring_tool_is_selected_and_executed(self):

        mock_function = Mock(
            return_value="Reorder point monitoring completed"
        )

        @tool("stock_level_monitoring_tool")
        def stock_level_monitoring_tool() -> str:
            """Retrieve current stock levels."""
            return "Stock levels"

        @tool("stockout_detection_tool")
        def stockout_detection_tool() -> str:
            """Detect current and potential stockouts."""
            return "Stockout detection"

        @tool("overstock_detection_tool")
        def overstock_detection_tool() -> str:
            """Detect excess inventory."""
            return "Overstock detection"

        @tool("inventory_turnover_analysis_tool")
        def inventory_turnover_analysis_tool() -> str:
            """Analyze inventory turnover."""
            return "Inventory turnover analysis"

        @tool("reorder_point_monitoring_tool")
        def reorder_point_monitoring_tool() -> str:
            """Monitor inventory reorder points."""
            return mock_function()

        fake_llm = FakeLLM([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "reorder_point_monitoring_tool",
                        "args": {},
                        "id": "call_reorder_001",
                        "type": "tool_call"
                    }
                ]
            )
        ])

        graph = build_inventory_graph(
            llm=fake_llm,
            tools=[
                stock_level_monitoring_tool,
                stockout_detection_tool,
                overstock_detection_tool,
                inventory_turnover_analysis_tool,
                reorder_point_monitoring_tool,
            ]
        )

        agent_input = self.create_agent_input(
            "reorder_point_monitoring"
        )

        result = graph.invoke({
            "agent_input": agent_input,
            "messages": []
        })

        mock_function.assert_called_once()

        tool_messages = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        ]

        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(
            tool_messages[0].name,
            "reorder_point_monitoring_tool"
        )
        self.assertEqual(
            tool_messages[0].content,
            "Reorder point monitoring completed"
        )

    def test_inventory_risk_assessment_tool_is_selected_and_executed(self):

        mock_function = Mock(
            return_value="Inventory risk assessment completed"
        )

        @tool("stock_level_monitoring_tool")
        def stock_level_monitoring_tool() -> str:
            """Retrieve current stock levels."""
            return "Stock levels"

        @tool("stockout_detection_tool")
        def stockout_detection_tool() -> str:
            """Detect current and potential stockouts."""
            return "Stockout detection"

        @tool("overstock_detection_tool")
        def overstock_detection_tool() -> str:
            """Detect excess inventory."""
            return "Overstock detection"

        @tool("inventory_turnover_analysis_tool")
        def inventory_turnover_analysis_tool() -> str:
            """Analyze inventory turnover."""
            return "Inventory turnover analysis"

        @tool("reorder_point_monitoring_tool")
        def reorder_point_monitoring_tool() -> str:
            """Monitor inventory reorder points."""
            return "Reorder point monitoring"

        @tool("inventory_risk_assessment_tool")
        def inventory_risk_assessment_tool() -> str:
            """Assess inventory risks."""
            return mock_function()

        fake_llm = FakeLLM([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "inventory_risk_assessment_tool",
                        "args": {},
                        "id": "call_risk_001",
                        "type": "tool_call"
                    }
                ]
            )
        ])

        graph = build_inventory_graph(
            llm=fake_llm,
            tools=[
                stock_level_monitoring_tool,
                stockout_detection_tool,
                overstock_detection_tool,
                inventory_turnover_analysis_tool,
                reorder_point_monitoring_tool,
                inventory_risk_assessment_tool,
            ]
        )

        agent_input = self.create_agent_input(
            "inventory_risk_assessment"
        )

        result = graph.invoke({
            "agent_input": agent_input,
            "messages": []
        })

        mock_function.assert_called_once()

        tool_messages = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        ]

        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(
            tool_messages[0].name,
            "inventory_risk_assessment_tool"
        )
        self.assertEqual(
            tool_messages[0].content,
            "Inventory risk assessment completed"
        )

    def test_warehouse_capacity_analysis_tool_is_selected_and_executed(self):

        mock_function = Mock(
            return_value="Warehouse capacity analysis completed"
        )

        @tool("stock_level_monitoring_tool")
        def stock_level_monitoring_tool() -> str:
            """Retrieve current stock levels."""
            return "Stock levels"

        @tool("stockout_detection_tool")
        def stockout_detection_tool() -> str:
            """Detect current and potential stockouts."""
            return "Stockout detection"

        @tool("overstock_detection_tool")
        def overstock_detection_tool() -> str:
            """Detect excess inventory."""
            return "Overstock detection"

        @tool("inventory_turnover_analysis_tool")
        def inventory_turnover_analysis_tool() -> str:
            """Analyze inventory turnover."""
            return "Inventory turnover analysis"

        @tool("reorder_point_monitoring_tool")
        def reorder_point_monitoring_tool() -> str:
            """Monitor inventory reorder points."""
            return "Reorder point monitoring"

        @tool("inventory_risk_assessment_tool")
        def inventory_risk_assessment_tool() -> str:
            """Assess inventory risks."""
            return "Inventory risk assessment"

        @tool("warehouse_capacity_analysis_tool")
        def warehouse_capacity_analysis_tool() -> str:
            """Analyze warehouse capacity."""
            return mock_function()

        fake_llm = FakeLLM([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "warehouse_capacity_analysis_tool",
                        "args": {},
                        "id": "call_capacity_001",
                        "type": "tool_call"
                    }
                ]
            )
        ])

        graph = build_inventory_graph(
            llm=fake_llm,
            tools=[
                stock_level_monitoring_tool,
                stockout_detection_tool,
                overstock_detection_tool,
                inventory_turnover_analysis_tool,
                reorder_point_monitoring_tool,
                inventory_risk_assessment_tool,
                warehouse_capacity_analysis_tool,
            ]
        )

        agent_input = self.create_agent_input(
            "warehouse_capacity_analysis"
        )

        result = graph.invoke({
            "agent_input": agent_input,
            "messages": []
        })

        mock_function.assert_called_once()

        tool_messages = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        ]

        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(
            tool_messages[0].name,
            "warehouse_capacity_analysis_tool"
        )
        self.assertEqual(
            tool_messages[0].content,
            "Warehouse capacity analysis completed"
        )

    def test_replenishment_requirement_analysis_tool_is_selected_and_executed(self):

        mock_function = Mock(
            return_value="Replenishment requirement analysis completed"
        )

        @tool("stock_level_monitoring_tool")
        def stock_level_monitoring_tool() -> str:
            """Retrieve current stock levels."""
            return "Stock levels"

        @tool("stockout_detection_tool")
        def stockout_detection_tool() -> str:
            """Detect current and potential stockouts."""
            return "Stockout detection"

        @tool("overstock_detection_tool")
        def overstock_detection_tool() -> str:
            """Detect excess inventory."""
            return "Overstock detection"

        @tool("inventory_turnover_analysis_tool")
        def inventory_turnover_analysis_tool() -> str:
            """Analyze inventory turnover."""
            return "Inventory turnover analysis"

        @tool("reorder_point_monitoring_tool")
        def reorder_point_monitoring_tool() -> str:
            """Monitor inventory reorder points."""
            return "Reorder point monitoring"

        @tool("inventory_risk_assessment_tool")
        def inventory_risk_assessment_tool() -> str:
            """Assess inventory risks."""
            return "Inventory risk assessment"

        @tool("warehouse_capacity_analysis_tool")
        def warehouse_capacity_analysis_tool() -> str:
            """Analyze warehouse capacity."""
            return "Warehouse capacity analysis"

        @tool("replenishment_requirement_analysis_tool")
        def replenishment_requirement_analysis_tool() -> str:
            """Analyze replenishment requirements."""
            return mock_function()

        fake_llm = FakeLLM([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "replenishment_requirement_analysis_tool",
                        "args": {},
                        "id": "call_replenishment_001",
                        "type": "tool_call"
                    }
                ]
            )
        ])

        graph = build_inventory_graph(
            llm=fake_llm,
            tools=[
                stock_level_monitoring_tool,
                stockout_detection_tool,
                overstock_detection_tool,
                inventory_turnover_analysis_tool,
                reorder_point_monitoring_tool,
                inventory_risk_assessment_tool,
                warehouse_capacity_analysis_tool,
                replenishment_requirement_analysis_tool,
            ]
        )

        agent_input = self.create_agent_input(
            "replenishment_requirement_analysis"
        )

        result = graph.invoke({
            "agent_input": agent_input,
            "messages": []
        })

        mock_function.assert_called_once()

        tool_messages = [
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        ]

        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(
            tool_messages[0].name,
            "replenishment_requirement_analysis_tool"
        )
        self.assertEqual(
            tool_messages[0].content,
            "Replenishment requirement analysis completed"
        )

    def test_system_prompt_defines_capability_tool_mapping(self):

        @tool("test_tool")
        def test_tool() -> str:
            """Test tool."""
            return "test"

        fake_llm = FakeLLM([
            AIMessage(content="Test response")
        ])

        graph = build_inventory_graph(
            llm=fake_llm,
            tools=[test_tool]
        )

        agent_input = self.create_agent_input(
            "stockout_detection"
        )

        graph.invoke({
            "agent_input": agent_input,
            "messages": []
        })

        system_message = fake_llm.invocations[0][0]

        self.assertIn(
            "stock_level_monitoring_tool",
            system_message.content
        )

        self.assertIn(
            "stockout_detection_tool",
            system_message.content
        )

        self.assertIn(
            "overstock_detection_tool",
            system_message.content
        )

        self.assertIn(
            "inventory_turnover_analysis_tool",
            system_message.content
        )

        self.assertIn(
            "reorder_point_monitoring_tool",
            system_message.content
        )

        self.assertIn(
            "inventory_risk_assessment_tool",
            system_message.content
        )

        self.assertIn(
            "warehouse_capacity_analysis_tool",
            system_message.content
        )

        self.assertIn(
            "replenishment_requirement_analysis_tool",
            system_message.content
        )


if __name__ == "__main__":
    unittest.main()
