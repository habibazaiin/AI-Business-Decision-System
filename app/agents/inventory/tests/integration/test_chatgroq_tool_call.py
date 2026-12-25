
import unittest

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from app.agents.inventory.config.llm import get_llm


@tool("stock_level_monitoring_probe")
def stock_level_monitoring_probe(scope: str) -> str:
    """
    Retrieve stock levels for the requested inventory scope.
    Use 'all' to retrieve all products and warehouses.
    """
    return "Test tool response"


class TestChatGroqToolCalling(unittest.TestCase):

    def test_chatgroq_selects_tool(self):

        # Initialize ChatGroq
        llm = get_llm()

        # Bind the test tool to the LLM
        llm_with_tools = llm.bind_tools(
            [stock_level_monitoring_probe],
            tool_choice="auto"
        )

        # Send a small task to the model
        response = llm_with_tools.invoke([
            SystemMessage(
                content=(
                    "You are an inventory assistant. "
                    "Use available tools when requested."
                )
            ),
            HumanMessage(
                content=(
                    "Retrieve current stock levels for all products "
                    "across all warehouses. "
                    "You must call the stock monitoring tool."
                )
            )
        ])

        # Test 1: LLM returns a tool call
        self.assertTrue(
            response.tool_calls,
            "ChatGroq did not return any tool calls."
        )

        # Test 2: Correct tool is selected
        selected_tool = response.tool_calls[0]["name"]

        self.assertEqual(
            selected_tool,
            "stock_level_monitoring_probe"
        )

        # Test 3: Tool arguments are returned
        arguments = response.tool_calls[0]["args"]

        self.assertIn("scope", arguments)
        self.assertEqual(arguments["scope"], "all")

        print("\nChatGroq Tool Calling successful!")
        print("Selected tool:", selected_tool)
        print("Tool arguments:", arguments)
        print("Usage:", response.usage_metadata)


if __name__ == "__main__":
    unittest.main()
