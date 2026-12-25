
import unittest

from langchain_core.messages import ToolMessage

from app.agents.inventory.graph import build_inventory_graph
from app.contracts.agent_input import AgentInput


class TestInventoryGraphIntegration(unittest.TestCase):

    def setUp(self):
        self.graph = build_inventory_graph()

    def test_llm_selects_stock_level_tool(self):

        # Simulate a task received from Supervisor Agent
        agent_input = AgentInput(
            request_id="REQ_GRAPH_001",
            task_id="TASK_GRAPH_001",
            task_type="stock_level_monitoring",
            task_description=(
                "Retrieve the latest stock levels "
                "for all products across all warehouses."
            ),
            user_request=(
                "Show me the current inventory levels "
                "and summarize the available stock."
            ),
            objective=(
                "Monitor current stock levels using "
                "actual inventory database records."
            ),
            context={
                "scope": "all products and warehouses"
            },
            data_references=[],
            constraints={
                "use_actual_data": True,
                "do_not_invent_quantities": True
            },
            agent_name="inventory_agent"
        )

        result = self.graph.invoke({
            "agent_input": agent_input,
            "messages": []
        })

        messages = result["messages"]

        # Test 1: LLM must execute a tool
        tool_messages = [
            message
            for message in messages
            if isinstance(message, ToolMessage)
        ]

        self.assertGreater(
            len(tool_messages),
            0,
            "LLM did not execute any tool."
        )

        # Test 2: Correct tool must be selected
        self.assertEqual(
            tool_messages[0].name,
            "stock_level_monitoring_tool"
        )

        # Test 3: LLM must produce a final response
        final_message = messages[-1]

        self.assertTrue(final_message.content)

        print("\nInventory Graph integration test passed!")
        print("Selected tool:", tool_messages[0].name)
        print("Tool executions:", len(tool_messages))
        print("Final response:", final_message.content)


if __name__ == "__main__":
    unittest.main()
