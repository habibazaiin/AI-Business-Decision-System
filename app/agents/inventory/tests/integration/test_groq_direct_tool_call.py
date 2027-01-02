
import os
import unittest
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq


class TestGroqDirectToolCall(unittest.TestCase):

    def test_direct_groq_tool_call(self):

        # Load environment variables
        env_path = Path(__file__).resolve().parents[2] / ".env"
        load_dotenv(env_path)

        api_key = os.getenv("GROQ_API_KEY")

        self.assertTrue(
            api_key,
            "GROQ_API_KEY is missing."
        )

        # Initialize Groq client
        client = Groq(
            api_key=api_key,
            max_retries=0
        )

        # Define a test tool with a valid JSON Schema
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "stock_level_monitoring_tool",
                    "description": (
                        "Retrieve the latest stock levels "
                        "across all products and warehouses."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "scope": {
                                "type": "string",
                                "enum": ["all"],
                                "description": (
                                    "The scope of stock monitoring. "
                                    "Use all for all products and warehouses."
                                )
                            }
                        },
                        "required": ["scope"]
                    }
                }
            }
        ]

        # Send request to Groq
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",

            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an inventory assistant. "
                        "Use the available tool to retrieve stock levels."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        "Retrieve stock levels for all products "
                        "across all warehouses. "
                        "You must call the stock monitoring tool."
                    )
                }
            ],

            tools=tools,
            tool_choice="auto",
            max_completion_tokens=256,
            reasoning_effort="low",
            include_reasoning=False
        )

        # Extract model response
        message = response.choices[0].message

        # Test 1: Model must return a tool call
        self.assertTrue(
            message.tool_calls,
            "The model did not return a tool call."
        )

        # Test 2: Correct tool must be selected
        selected_tool = message.tool_calls[0].function.name

        self.assertEqual(
            selected_tool,
            "stock_level_monitoring_tool"
        )

        # Test 3: Tool arguments must be valid JSON
        import json

        arguments = json.loads(
            message.tool_calls[0].function.arguments
        )

        self.assertEqual(arguments["scope"], "all")

        print("\nDirect Groq Tool Calling successful!")
        print("Selected tool:", selected_tool)
        print("Tool arguments:", arguments)
        print("Token usage:", response.usage)


if __name__ == "__main__":
    unittest.main()
