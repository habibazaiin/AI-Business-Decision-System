import os
import unittest
from unittest.mock import MagicMock, patch

# Apply unit-test retry configuration before importing llm.py
os.environ.setdefault("GROQ_MAX_RETRIES", "0")

from langchain_core.tools import tool

from app.agents.inventory.agent import InventoryAgent
from app.agents.inventory.config import llm as llm_config
from app.agents.inventory.graph import build_inventory_graph
from app.agents.inventory.tests.contract_assertions import (
    assert_valid_agent_output,
)
from app.contracts.agent_input import AgentInput


class TestInventoryLLMConfig(unittest.TestCase):

    def test_unit_test_env_sets_zero_retries_before_llm_import(self):
        self.assertEqual(os.environ.get("GROQ_MAX_RETRIES"), "0")

    def test_get_llm_uses_default_retries_and_timeout_when_unset(self):
        env = {
            "GROQ_API_KEY": "gsk_test_dummy_key",
            "GROQ_MODEL": "openai/gpt-oss-20b",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch.object(llm_config, "ChatGroq") as mock_chat_groq:
                llm_config.get_llm()

                mock_chat_groq.assert_called_once_with(
                    model="openai/gpt-oss-20b",
                    api_key="gsk_test_dummy_key",
                    temperature=0,
                    max_tokens=None,
                    reasoning_effort="low",
                    model_kwargs={
                        "max_completion_tokens": 256,
                        "include_reasoning": False,
                    },
                    timeout=30.0,
                    max_retries=2,
                )

    def test_get_llm_uses_custom_retries_and_timeout(self):
        env = {
            "GROQ_API_KEY": "gsk_test_dummy_key",
            "GROQ_MODEL": "openai/gpt-oss-20b",
            "GROQ_MAX_RETRIES": "0",
            "GROQ_TIMEOUT_SECONDS": "45.5",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch.object(llm_config, "ChatGroq") as mock_chat_groq:
                llm_config.get_llm()

                mock_chat_groq.assert_called_once_with(
                    model="openai/gpt-oss-20b",
                    api_key="gsk_test_dummy_key",
                    temperature=0,
                    max_tokens=None,
                    reasoning_effort="low",
                    model_kwargs={
                        "max_completion_tokens": 256,
                        "include_reasoning": False,
                    },
                    timeout=45.5,
                    max_retries=0,
                )

    def test_get_llm_constructs_real_chatgroq_with_timeout_and_retries_offline(
        self,
    ):
        """Verify ChatGroq accepts timeout and max_retries without making network calls."""
        env = {
            "GROQ_API_KEY": "gsk_test_dummy_key",
            "GROQ_MODEL": "openai/gpt-oss-20b",
            "GROQ_MAX_RETRIES": "0",
            "GROQ_TIMEOUT_SECONDS": "15",
        }
        with patch.dict(os.environ, env, clear=True):
            model = llm_config.get_llm()
            self.assertEqual(model.max_retries, 0)
            self.assertEqual(model.request_timeout, 15.0)
            self.assertEqual(model.model_name, "openai/gpt-oss-20b")

    def test_invalid_groq_max_retries_values_raise_clear_value_error(self):
        invalid_values = ["-1", "abc", "1.5"]
        for bad_value in invalid_values:
            with self.subTest(GROQ_MAX_RETRIES=bad_value):
                env = {
                    "GROQ_API_KEY": "gsk_test_dummy_key",
                    "GROQ_MODEL": "openai/gpt-oss-20b",
                    "GROQ_MAX_RETRIES": bad_value,
                }
                with patch.dict(os.environ, env, clear=True):
                    with self.assertRaisesRegex(
                        ValueError, "Invalid GROQ_MAX_RETRIES"
                    ):
                        llm_config.get_llm()

    def test_invalid_groq_timeout_seconds_values_raise_clear_value_error(self):
        invalid_values = ["0", "-5", "abc", "nan", "inf"]
        for bad_value in invalid_values:
            with self.subTest(GROQ_TIMEOUT_SECONDS=bad_value):
                env = {
                    "GROQ_API_KEY": "gsk_test_dummy_key",
                    "GROQ_MODEL": "openai/gpt-oss-20b",
                    "GROQ_TIMEOUT_SECONDS": bad_value,
                }
                with patch.dict(os.environ, env, clear=True):
                    with self.assertRaisesRegex(
                        ValueError, "Invalid GROQ_TIMEOUT_SECONDS"
                    ):
                        llm_config.get_llm()

    def test_exhausted_retries_still_return_valid_llm_api_error_without_secret_leak(
        self,
    ):
        """
        Verify that when provider retries are exhausted (no custom agent-level
        retry loop), InventoryAgent returns a valid AgentOutput with
        LLM_API_ERROR and redacts any sensitive key/provider detail.
        """
        @tool("stock_level_monitoring_tool")
        def dummy_stock_tool() -> dict:
            """Dummy stock tool."""
            return {"record_count": 0, "stock_levels": []}

        class _ExhaustedRetryLLM:
            def __init__(self):
                self.invocations = 0

            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                self.invocations += 1
                raise TimeoutError(
                    "Request timed out after retries with key gsk_live_secret_999"
                )

        fake_llm = _ExhaustedRetryLLM()
        graph = build_inventory_graph(llm=fake_llm, tools=[dummy_stock_tool])
        agent = InventoryAgent(graph=graph)

        agent_input = AgentInput(
            request_id="REQ_RETRY_001",
            task_id="TASK_RETRY_001",
            task_type="stock_level_monitoring",
            task_description="Monitor stock levels.",
            user_request="Show current stock levels.",
            objective="Monitor stock levels.",
            agent_name="inventory_agent",
        )

        result = agent.run(agent_input)

        # Agent does NOT wrap LLM execution in a custom retry loop
        self.assertEqual(fake_llm.invocations, 1)

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_RETRY_001",
            expected_task_id="TASK_RETRY_001",
            expected_status="failed",
            expected_error_code="LLM_API_ERROR",
            check_sensitive_leakage=True,
        )
        self.assertIn("timed out", result.errors[0].message.lower())
        self.assertNotIn("gsk_live_secret_999", result.errors[0].message)


if __name__ == "__main__":
    unittest.main()
