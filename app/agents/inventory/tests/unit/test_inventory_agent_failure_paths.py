import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from app.agents.inventory.agent import InventoryAgent
from app.agents.inventory.graph import build_inventory_graph
from app.agents.inventory.tests.contract_assertions import (
    assert_valid_agent_output,
)
from app.agents.inventory.services.stock_level_service import (
    StockLevelService,
)
from app.agents.inventory.services.stockout_detection_service import (
    StockoutDetectionService,
)
from app.agents.inventory.tools.stock_level_tools import (
    create_stock_level_monitoring_tool,
)
from app.agents.inventory.tools.stockout_detection_tools import (
    create_stockout_detection_tool,
)
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentOutput


class _ControlledFakeLLM:
    """Deterministic offline LLM stub supporting responses or exceptions."""

    def __init__(self, response=None, error: Exception | None = None):
        self._response = response
        self._error = error
        self.bound_tools = []
        self.call_count = 0

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages):
        self.call_count += 1
        if self._error is not None:
            raise self._error
        return self._response


class TestInventoryAgentRealisticFailurePaths(unittest.TestCase):
    """
    Tests realistic failure paths through the actual build_inventory_graph(),
    LangGraph ToolNode, and InventoryAgent.run(), plus targeted regression
    tests for Fix 1 (unsupported capability), Fix 2 (ToolNode error & JSON
    separation), and Fix 3 (LLM API & DB error classification).
    """

    def _make_agent_input(self, task_type: str = "stock_level_monitoring"):
        return AgentInput(
            request_id="REQ_FAIL_001",
            task_id="TASK_FAIL_001",
            task_type=task_type,
            task_description=f"Execute {task_type}.",
            user_request=f"Run {task_type} across all warehouses.",
            objective=f"Verify failure handling for {task_type}.",
            context={},
            data_references=[],
            constraints={},
            agent_name="inventory_agent",
        )

    def _assert_valid_failed_output(
        self,
        result: AgentOutput,
        expected_code: str,
    ):
        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_FAIL_001",
            expected_task_id="TASK_FAIL_001",
            expected_status="failed",
            expected_error_code=expected_code,
            check_sensitive_leakage=True,
        )
        self.assertEqual(result.data, {})
        self.assertEqual(result.metrics, {})
        self.assertEqual(len(result.errors), 1)

    def test_tool_execution_failure_through_real_graph_and_tool_node(self):
        """
        Verify actual ToolNode behavior when a tool raises a runtime exception
        and verify InventoryAgent returns TOOL_EXECUTION_ERROR with safe
        diagnostic context.
        """
        tool_invocations = Mock()

        @tool("stock_level_monitoring_tool")
        def failing_stock_level_tool() -> dict:
            """Controlled test tool that raises an exception during execution."""
            tool_invocations()
            raise RuntimeError("Simulated tool execution crash")

        llm_response = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "stock_level_monitoring_tool",
                    "args": {},
                    "id": "call_tool_fail_001",
                    "type": "tool_call",
                }
            ],
        )

        # 1. Verify actual ToolNode behavior directly on the real graph
        graph_for_inspection = build_inventory_graph(
            llm=_ControlledFakeLLM(response=llm_response),
            tools=[failing_stock_level_tool],
        )
        agent_input = self._make_agent_input("stock_level_monitoring")

        with self.assertRaisesRegex(
            RuntimeError, "Simulated tool execution crash"
        ):
            graph_for_inspection.invoke({
                "agent_input": agent_input,
                "messages": [],
            })

        # 2. Verify InventoryAgent.run() handling through the real graph
        fake_llm = _ControlledFakeLLM(response=llm_response)
        real_graph = build_inventory_graph(
            llm=fake_llm,
            tools=[failing_stock_level_tool],
        )
        agent = InventoryAgent(graph=real_graph)

        result = agent.run(agent_input)

        self.assertEqual(fake_llm.call_count, 1)
        self.assertEqual(tool_invocations.call_count, 2)

        self._assert_valid_failed_output(result, "TOOL_EXECUTION_ERROR")
        self.assertIn(
            "Simulated tool execution crash",
            result.errors[0].message,
        )

    def test_tool_invocation_error_message_through_real_tool_node_and_agent(
        self,
    ):
        """
        Verify ToolNode emits ToolMessage(status='error') on invalid arguments,
        and InventoryAgent returns INVALID_TOOL_ARGUMENTS without calling
        json.loads().
        """
        mock_service = Mock()
        real_stockout_tool = create_stockout_detection_tool(
            service=mock_service
        )

        invalid_args_response = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "stockout_detection_tool",
                    "args": {"analysis_period_days": "not_an_integer"},
                    "id": "call_tool_invalid_args_001",
                    "type": "tool_call",
                }
            ],
        )

        # 1. Inspect actual ToolNode ToolMessage(status="error") on real graph
        graph_for_inspection = build_inventory_graph(
            llm=_ControlledFakeLLM(response=invalid_args_response),
            tools=[real_stockout_tool],
        )
        agent_input = self._make_agent_input("stockout_detection")

        graph_result = graph_for_inspection.invoke({
            "agent_input": agent_input,
            "messages": [],
        })

        tool_messages = [
            msg
            for msg in graph_result["messages"]
            if isinstance(msg, ToolMessage)
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertEqual(tool_messages[0].name, "stockout_detection_tool")
        self.assertEqual(getattr(tool_messages[0], "status", None), "error")
        self.assertIn("analysis_period_days", str(tool_messages[0].content))
        mock_service.detect_stockouts.assert_not_called()

        # 2. Verify InventoryAgent.run() handles status=="error" BEFORE json.loads()
        fake_llm = _ControlledFakeLLM(response=invalid_args_response)
        real_graph = build_inventory_graph(
            llm=fake_llm,
            tools=[real_stockout_tool],
        )
        agent = InventoryAgent(graph=real_graph)

        with patch("app.agents.inventory.agent.json.loads") as mock_json_loads:
            result = agent.run(agent_input)
            mock_json_loads.assert_not_called()

        self.assertEqual(fake_llm.call_count, 1)
        mock_service.detect_stockouts.assert_not_called()

        self._assert_valid_failed_output(result, "INVALID_TOOL_ARGUMENTS")
        self.assertIn("analysis_period_days", result.errors[0].message)

    def test_unsupported_task_with_realistic_no_tool_llm_response(self):
        """
        Verify Fix 1: unsupported task_type is rejected before invoking the
        graph or LLM, returning status='failed' and UNSUPPORTED_CAPABILITY.
        """
        tool_called = Mock()

        @tool("stock_level_monitoring_tool")
        def tracked_stock_tool() -> dict:
            """Tracked stock tool that must not execute for unsupported tasks."""
            tool_called()
            return {"record_count": 0, "stock_levels": []}

        fake_llm = _ControlledFakeLLM(
            response=AIMessage(content="Not implemented yet.")
        )
        real_graph = build_inventory_graph(
            llm=fake_llm,
            tools=[tracked_stock_tool],
        )
        agent = InventoryAgent(graph=real_graph)
        agent_input = self._make_agent_input("supplier_contract_negotiation")

        result = agent.run(agent_input)

        # Neither LLM nor any capability tool was invoked
        self.assertEqual(fake_llm.call_count, 0)
        tool_called.assert_not_called()

        self._assert_valid_failed_output(result, "UNSUPPORTED_CAPABILITY")
        self.assertIn(
            "supplier_contract_negotiation",
            result.errors[0].message,
        )

    def test_unsupported_task_does_not_invoke_graph(self):
        """Verify graph.invoke is never called for unsupported capabilities."""
        mock_graph = Mock()
        agent = InventoryAgent(graph=mock_graph)
        agent_input = self._make_agent_input("unsupported_inventory_task")

        result = agent.run(agent_input)

        mock_graph.invoke.assert_not_called()
        self._assert_valid_failed_output(result, "UNSUPPORTED_CAPABILITY")

    def test_llm_api_failure_during_graph_execution(self):
        """
        Verify Fix 3: LLM API exception inside the real graph returns
        status='failed' and error code LLM_API_ERROR.
        """
        tool_called = Mock()

        @tool("stock_level_monitoring_tool")
        def tracked_stock_tool() -> dict:
            """Tracked stock tool that must not execute if LLM fails."""
            tool_called()
            return {"record_count": 0, "stock_levels": []}

        failing_llm = _ControlledFakeLLM(
            error=RuntimeError(
                "429 Too Many Requests: Groq API rate_limit_exceeded"
            )
        )
        real_graph = build_inventory_graph(
            llm=failing_llm,
            tools=[tracked_stock_tool],
        )
        agent = InventoryAgent(graph=real_graph)
        agent_input = self._make_agent_input("stock_level_monitoring")

        result = agent.run(agent_input)

        self.assertEqual(failing_llm.call_count, 1)
        tool_called.assert_not_called()

        self._assert_valid_failed_output(result, "LLM_API_ERROR")
        self.assertIn("rate limit", result.errors[0].message.lower())

    def test_llm_api_error_does_not_expose_secrets_or_provider_payload(self):
        """Verify LLM_API_ERROR never leaks API keys or Authorization tokens."""
        @tool("stock_level_monitoring_tool")
        def dummy_tool() -> dict:
            """Dummy tool."""
            return {"record_count": 0, "stock_levels": []}

        failing_llm = _ControlledFakeLLM(
            error=RuntimeError(
                "401 Unauthorized: Invalid API key gsk_super_secret_12345 "
                "in header Authorization: Bearer gsk_super_secret_12345"
            )
        )
        real_graph = build_inventory_graph(
            llm=failing_llm,
            tools=[dummy_tool],
        )
        agent = InventoryAgent(graph=real_graph)
        agent_input = self._make_agent_input("stock_level_monitoring")

        result = agent.run(agent_input)

        self._assert_valid_failed_output(result, "LLM_API_ERROR")
        self.assertNotIn("gsk_super_secret_12345", result.errors[0].message)
        self.assertNotIn("gsk_super_secret_12345", result.summary)
        self.assertIn("authentication", result.errors[0].message.lower())

    def test_database_repository_failure_through_real_tool_service_and_graph(
        self,
    ):
        """
        Verify realistic Database/Repository failure propagating through the
        real stock_level_monitoring_tool, StockLevelService, ToolNode, and
        InventoryAgent.run() returns DATABASE_ERROR without leaking DSN/secrets.
        """
        failing_repository = Mock()
        failing_repository.get_latest_snapshots.side_effect = ConnectionError(
            "PostgreSQL connection refused: "
            "postgresql+psycopg://admin:top_secret_pw@db.internal.host:5432/prod"
        )

        service = StockLevelService(repository=failing_repository)
        real_stock_tool = create_stock_level_monitoring_tool(service=service)

        fake_llm = _ControlledFakeLLM(
            response=AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "stock_level_monitoring_tool",
                        "args": {},
                        "id": "call_db_fail_001",
                        "type": "tool_call",
                    }
                ],
            )
        )
        real_graph = build_inventory_graph(
            llm=fake_llm,
            tools=[real_stock_tool],
        )
        agent = InventoryAgent(graph=real_graph)
        agent_input = self._make_agent_input("stock_level_monitoring")

        result = agent.run(agent_input)

        self.assertEqual(fake_llm.call_count, 1)
        failing_repository.get_latest_snapshots.assert_called_once()

        self._assert_valid_failed_output(result, "DATABASE_ERROR")
        self.assertIn("connection", result.errors[0].message.lower())
        self.assertNotIn("top_secret_pw", result.errors[0].message)
        self.assertNotIn("db.internal.host", result.errors[0].message)

    def test_service_value_error_through_real_tool_and_graph(self):
        """
        Verify a Service-level ValueError (e.g., invalid parameter value)
        returns TOOL_EXECUTION_ERROR with safe diagnostic context.
        """
        service = StockoutDetectionService(repository=Mock())
        real_stockout_tool = create_stockout_detection_tool(service=service)

        fake_llm = _ControlledFakeLLM(
            response=AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "stockout_detection_tool",
                        "args": {"analysis_period_days": 0},
                        "id": "call_svc_val_err_001",
                        "type": "tool_call",
                    }
                ],
            )
        )
        real_graph = build_inventory_graph(
            llm=fake_llm,
            tools=[real_stockout_tool],
        )
        agent = InventoryAgent(graph=real_graph)
        agent_input = self._make_agent_input("stockout_detection")

        result = agent.run(agent_input)

        self._assert_valid_failed_output(result, "TOOL_EXECUTION_ERROR")
        self.assertIn(
            "analysis_period_days must be positive",
            result.errors[0].message,
        )

    def test_explicit_error_tool_message_runtime_error_skips_json_loads_and_redacts_secrets(
        self,
    ):
        """
        Verify non-validation ToolMessage(status='error') returns
        TOOL_EXECUTION_ERROR without invoking json.loads() and redacts secrets.
        """
        mock_graph = Mock()
        mock_graph.invoke.return_value = {
            "messages": [
                ToolMessage(
                    content=(
                        "Runtime failure while calling endpoint "
                        "https://internal.example/api with password=my_secret_pw"
                    ),
                    tool_call_id="call_err_msg_001",
                    name="stock_level_monitoring_tool",
                    status="error",
                )
            ]
        }

        agent = InventoryAgent(graph=mock_graph)
        agent_input = self._make_agent_input("stock_level_monitoring")

        with patch("app.agents.inventory.agent.json.loads") as mock_json_loads:
            result = agent.run(agent_input)
            mock_json_loads.assert_not_called()

        self._assert_valid_failed_output(result, "TOOL_EXECUTION_ERROR")
        self.assertNotIn("my_secret_pw", result.errors[0].message)
        self.assertNotIn("internal.example", result.errors[0].message)

    def test_malformed_json_from_successful_tool_message_returns_invalid_tool_output(
        self,
    ):
        """
        Verify malformed JSON from a successful ToolMessage is handled
        separately from ToolNode errors via INVALID_TOOL_OUTPUT.
        """
        mock_graph = Mock()
        mock_graph.invoke.return_value = {
            "messages": [
                ToolMessage(
                    content="not-valid-json {{{",
                    tool_call_id="call_bad_json_001",
                    name="stock_level_monitoring_tool",
                    status="success",
                )
            ]
        }

        agent = InventoryAgent(graph=mock_graph)
        agent_input = self._make_agent_input("stock_level_monitoring")

        result = agent.run(agent_input)

        self._assert_valid_failed_output(result, "INVALID_TOOL_OUTPUT")
        self.assertIn("non-JSON", result.errors[0].message)

    def test_non_dict_json_from_successful_tool_message_returns_invalid_tool_output(
        self,
    ):
        """Verify valid JSON that is not a JSON object returns INVALID_TOOL_OUTPUT."""
        mock_graph = Mock()
        mock_graph.invoke.return_value = {
            "messages": [
                ToolMessage(
                    content="[1, 2, 3]",
                    tool_call_id="call_list_json_001",
                    name="stock_level_monitoring_tool",
                    status="success",
                )
            ]
        }

        agent = InventoryAgent(graph=mock_graph)
        agent_input = self._make_agent_input("stock_level_monitoring")

        result = agent.run(agent_input)

        self._assert_valid_failed_output(result, "INVALID_TOOL_OUTPUT")
        self.assertIn("JSON object", result.errors[0].message)

    def test_supported_task_with_no_tool_call_returns_valid_partial_output(
        self,
    ):
        """
        Preserve existing partial behavior when the LLM returns a plain
        response without calling any tool for a supported capability, and
        explicitly validate its AgentOutput contract.
        """
        tool_called = Mock()

        @tool("stock_level_monitoring_tool")
        def tracked_stock_tool() -> dict:
            """Tracked stock tool that was not called by the LLM."""
            tool_called()
            return {"record_count": 0, "stock_levels": []}

        llm_reply = "Additional scope details are needed before querying stock."
        fake_llm = _ControlledFakeLLM(response=AIMessage(content=llm_reply))
        real_graph = build_inventory_graph(
            llm=fake_llm,
            tools=[tracked_stock_tool],
        )
        agent = InventoryAgent(graph=real_graph)
        agent_input = self._make_agent_input("stock_level_monitoring")

        result = agent.run(agent_input)

        self.assertEqual(fake_llm.call_count, 1)
        tool_called.assert_not_called()

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_FAIL_001",
            expected_task_id="TASK_FAIL_001",
            expected_status="partial",
            expected_error_code="CAPABILITY_NOT_EXECUTED",
            check_sensitive_leakage=True,
        )
        self.assertEqual(result.summary, llm_reply)
        self.assertEqual(result.data, {})
        self.assertEqual(result.metrics, {})
        self.assertEqual(len(result.errors), 1)
        self.assertEqual(result.errors[0].message, llm_reply)


if __name__ == "__main__":
    unittest.main()
