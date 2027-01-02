import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from app.agents.inventory.agent import InventoryAgent
from app.agents.inventory.config import logging as inv_logging
from app.agents.inventory.graph import build_inventory_graph
from app.agents.inventory.tests.contract_assertions import (
    assert_valid_agent_output,
)
from app.contracts.agent_input import AgentInput


class _StubLLM:
    def __init__(self, response=None, error=None):
        self._response = response
        self._error = error

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if self._error is not None:
            raise self._error
        return self._response


class TestInventoryLogging(unittest.TestCase):

    def _make_input(self, task_type: str = "stockout_detection") -> AgentInput:
        return AgentInput(
            request_id="REQ_LOG_001",
            task_id="TASK_LOG_001",
            task_type=task_type,
            task_description=f"Run {task_type}.",
            user_request=f"Execute {task_type}.",
            objective=f"Verify logging for {task_type}.",
            agent_name="inventory_agent",
        )

    def test_default_log_path_and_env_override(self):
        with patch.dict(os.environ, {}, clear=True):
            default_path = inv_logging.resolve_log_file_path()
            self.assertEqual(default_path, inv_logging.DEFAULT_LOG_FILE)
            self.assertEqual(default_path.name, "inventory_agent.jsonl")
            self.assertEqual(default_path.parent.name, "logs")

        custom_path = Path("custom_dir/custom_inventory.jsonl")
        with patch.dict(
            os.environ,
            {"INVENTORY_LOG_FILE": str(custom_path)},
            clear=True,
        ):
            self.assertEqual(inv_logging.resolve_log_file_path(), custom_path)

    def test_logging_is_automatically_disabled_during_unit_tests(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "should_not_exist.jsonl"

            # Even with INVENTORY_LOGGING_ENABLED unset, unittest presence disables logging
            with patch.dict(
                os.environ,
                {"INVENTORY_LOG_FILE": str(target)},
                clear=True,
            ):
                self.assertFalse(inv_logging.is_logging_enabled())
                written = inv_logging.log_inventory_execution(
                    request_id="REQ_1",
                    task_id="TASK_1",
                    agent_name="inventory_agent",
                    task_type="stock_level_monitoring",
                    expected_tool="stock_level_monitoring_tool",
                    selected_tool="stock_level_monitoring_tool",
                    tool_args={},
                    status="completed",
                    record_count=5,
                    duration_ms=12.3,
                )
                self.assertFalse(written)
                self.assertFalse(target.exists())

    def test_successful_agent_run_writes_complete_jsonl_record_with_token_usage(
        self,
    ):
        @tool("stockout_detection_tool")
        def mock_stockout_tool(analysis_period_days: int = 30) -> dict:
            """Mock stockout detection tool."""
            return {
                "record_count": 2,
                "stockout_results": [
                    {"product_id": "P1", "warehouse_id": "W1", "status": "healthy"},
                    {"product_id": "P2", "warehouse_id": "W1", "status": "at_risk"},
                ],
            }

        ai_response = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "stockout_detection_tool",
                    "args": {"analysis_period_days": 45},
                    "id": "call_log_001",
                    "type": "tool_call",
                }
            ],
            usage_metadata={
                "input_tokens": 1820,
                "output_tokens": 42,
                "total_tokens": 1862,
            },
        )
        graph = build_inventory_graph(
            llm=_StubLLM(response=ai_response),
            tools=[mock_stockout_tool],
        )
        agent = InventoryAgent(graph=graph)

        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "nested" / "inventory_agent.jsonl"
            with patch.dict(
                os.environ,
                {
                    "INVENTORY_LOGGING_ENABLED": "1",
                    "INVENTORY_LOG_FILE": str(log_path),
                },
                clear=True,
            ):
                result = agent.run(self._make_input("stockout_detection"))

            assert_valid_agent_output(
                self,
                result,
                expected_request_id="REQ_LOG_001",
                expected_task_id="TASK_LOG_001",
                expected_status="completed",
            )
            self.assertTrue(log_path.exists())

            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            entry = json.loads(lines[0])

            self.assertIn("timestamp", entry)
            self.assertEqual(entry["agent_name"], "inventory_agent")
            self.assertEqual(entry["request_id"], "REQ_LOG_001")
            self.assertEqual(entry["task_id"], "TASK_LOG_001")
            self.assertEqual(entry["task_type"], "stockout_detection")
            self.assertEqual(entry["expected_tool"], "stockout_detection_tool")
            self.assertEqual(entry["selected_tool"], "stockout_detection_tool")
            self.assertEqual(entry["tool_args"], {"analysis_period_days": 45})
            self.assertEqual(entry["status"], "completed")
            self.assertEqual(entry["record_count"], 2)
            self.assertIsInstance(entry["duration_ms"], float)
            self.assertGreaterEqual(entry["duration_ms"], 0.0)
            self.assertEqual(
                entry["token_usage"],
                {
                    "input_tokens": 1820,
                    "output_tokens": 42,
                    "total_tokens": 1862,
                },
            )
            self.assertIsNone(entry["error_code"])
            self.assertIsNone(entry["error_message"])
            # Must NOT dump raw data rows into the log
            self.assertNotIn("stockout_results", entry)

    def test_unsupported_partial_and_error_paths_log_sanitized_jsonl_records(
        self,
    ):
        @tool("stock_level_monitoring_tool")
        def dummy_tool() -> dict:
            """Dummy stock tool."""
            return {"record_count": 0, "stock_levels": []}

        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "events.jsonl"
            with patch.dict(
                os.environ,
                {
                    "INVENTORY_LOGGING_ENABLED": "1",
                    "INVENTORY_LOG_FILE": str(log_path),
                },
                clear=True,
            ):
                # 1. Unsupported capability (no graph/LLM invocation)
                mock_graph = Mock()
                agent_unsup = InventoryAgent(graph=mock_graph)
                res_unsup = agent_unsup.run(self._make_input("not_supported"))
                mock_graph.invoke.assert_not_called()
                assert_valid_agent_output(
                    self,
                    res_unsup,
                    expected_request_id="REQ_LOG_001",
                    expected_task_id="TASK_LOG_001",
                    expected_status="failed",
                    expected_error_code="UNSUPPORTED_CAPABILITY",
                )

                # 2. Partial (supported task, no tool called)
                graph_partial = build_inventory_graph(
                    llm=_StubLLM(response=AIMessage(content="Need more context.")),
                    tools=[dummy_tool],
                )
                res_partial = InventoryAgent(graph=graph_partial).run(
                    self._make_input("stock_level_monitoring")
                )
                assert_valid_agent_output(
                    self,
                    res_partial,
                    expected_request_id="REQ_LOG_001",
                    expected_task_id="TASK_LOG_001",
                    expected_status="partial",
                    expected_error_code="CAPABILITY_NOT_EXECUTED",
                )

                # 3. LLM API error containing fake secret
                graph_llm_err = build_inventory_graph(
                    llm=_StubLLM(
                        error=RuntimeError(
                            "401 Unauthorized: gsk_secret_abc123 Bearer gsk_secret_abc123"
                        )
                    ),
                    tools=[dummy_tool],
                )
                res_err = InventoryAgent(graph=graph_llm_err).run(
                    self._make_input("stock_level_monitoring")
                )
                assert_valid_agent_output(
                    self,
                    res_err,
                    expected_request_id="REQ_LOG_001",
                    expected_task_id="TASK_LOG_001",
                    expected_status="failed",
                    expected_error_code="LLM_API_ERROR",
                    check_sensitive_leakage=True,
                )

            raw_text = log_path.read_text(encoding="utf-8")
            self.assertNotIn("gsk_secret_abc123", raw_text)

            records = [json.loads(line) for line in raw_text.strip().splitlines()]
            self.assertEqual(len(records), 3)

            self.assertEqual(records[0]["status"], "failed")
            self.assertEqual(records[0]["error_code"], "UNSUPPORTED_CAPABILITY")
            self.assertIsNone(records[0]["selected_tool"])

            self.assertEqual(records[1]["status"], "partial")
            self.assertEqual(records[1]["error_code"], "CAPABILITY_NOT_EXECUTED")

            self.assertEqual(records[2]["status"], "failed")
            self.assertEqual(records[2]["error_code"], "LLM_API_ERROR")

    def test_sanitization_redacts_secrets_dsns_sensitive_keys_and_bounds_payloads(
        self,
    ):
        dirty_args = {
            "analysis_period_days": 30,
            "api_key": "gsk_must_hide_123",
            "db_password": "super_secret_password",
            "note": (
                "Connecting to postgresql+psycopg://admin:pw@host:5432/db "
                "with Bearer my_jwt_token and [SQL: SELECT * FROM secrets]"
            ),
            "big_list": list(range(30)),
            "long_text": "x" * 500,
        }
        record = inv_logging.build_execution_log_record(
            request_id="REQ_SAN",
            task_id="TASK_SAN",
            agent_name="inventory_agent",
            task_type="stockout_detection",
            expected_tool="stockout_detection_tool",
            selected_tool="stockout_detection_tool",
            tool_args=dirty_args,
            status="failed",
            record_count=None,
            duration_ms=5.0,
            error_code="DATABASE_ERROR",
            error_message=(
                "Error on postgres://user:topsecret@db.internal/app "
                "api_key=sk-1234567890"
            ),
        )

        serialized = json.dumps(record)
        for forbidden in (
            "gsk_must_hide_123",
            "super_secret_password",
            "admin:pw",
            "my_jwt_token",
            "SELECT * FROM secrets",
            "topsecret",
            "sk-1234567890",
        ):
            self.assertNotIn(forbidden, serialized)

        self.assertEqual(record["tool_args"]["api_key"], "[REDACTED]")
        self.assertEqual(record["tool_args"]["db_password"], "[REDACTED]")
        self.assertEqual(record["tool_args"]["analysis_period_days"], 30)
        self.assertLessEqual(len(record["tool_args"]["long_text"]), 300)
        self.assertEqual(len(record["tool_args"]["big_list"]), 21)

    def test_logging_io_failure_never_breaks_agent_execution_or_modifies_output(
        self,
    ):
        @tool("stock_level_monitoring_tool")
        def mock_stock_tool() -> dict:
            """Mock stock tool."""
            return {
                "record_count": 1,
                "stock_levels": [
                    {
                        "product_id": "P001",
                        "warehouse_id": "WH_CAI",
                        "snapshot_date": "2026-12-13",
                        "on_hand_quantity": 50,
                        "reserved_quantity": 5,
                        "available_quantity": 45,
                    }
                ],
            }

        ai_response = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "stock_level_monitoring_tool",
                    "args": {},
                    "id": "call_io_fail_001",
                    "type": "tool_call",
                }
            ],
        )
        graph = build_inventory_graph(
            llm=_StubLLM(response=ai_response),
            tools=[mock_stock_tool],
        )
        agent = InventoryAgent(graph=graph)

        with patch.dict(
            os.environ,
            {"INVENTORY_LOGGING_ENABLED": "1"},
            clear=True,
        ):
            with patch.object(
                Path, "open", side_effect=PermissionError("Read-only filesystem")
            ):
                result = agent.run(self._make_input("stock_level_monitoring"))

        assert_valid_agent_output(
            self,
            result,
            expected_request_id="REQ_LOG_001",
            expected_task_id="TASK_LOG_001",
            expected_status="completed",
        )
        self.assertEqual(result.data["record_count"], 1)
        self.assertEqual(result.metrics["record_count"], 1)

    def test_logs_directory_is_ignored_by_inventory_gitignore(self):
        gitignore_path = (
            Path(__file__).resolve().parents[2] / ".gitignore"
        )
        lines = {
            line.strip()
            for line in gitignore_path.read_text(encoding="utf-8").splitlines()
        }
        self.assertIn("logs/", lines)


if __name__ == "__main__":
    unittest.main()
