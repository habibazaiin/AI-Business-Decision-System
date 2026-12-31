import logging
import time

import pytest

from app.contracts.agent_output import AgentError, AgentOutput, Finding, Recommendation
from app.contracts.supervisor_schemas import BusinessRequest, Task
from app.orchestration import execution_coordinator
from app.orchestration.workflow_logger import (
    WorkflowTraceLogger,
    extract_agent_trace_details,
    list_run_logs,
    read_run_log,
)
from app.shared.logging import configure_logging, get_agent_logger, log_agent_message


def test_configure_logging_is_idempotent(tmp_path):
    app_logger = logging.getLogger("app")
    original_handlers = list(app_logger.handlers)
    try:
        path1 = configure_logging(log_dir=tmp_path)
        path2 = configure_logging(log_dir=tmp_path)

        assert path1 == path2
        assert path1.name == "baseer_execution.log"
        assert (tmp_path / "runs").is_dir()

        baseer_handlers = [
            h for h in app_logger.handlers if getattr(h, "_baseer_handler", False)
        ]
        assert len(baseer_handlers) == 1

        logging.getLogger("app.orchestration.test").info("hello Arabic بصير")
        baseer_handlers[0].flush()
        content = path1.read_text(encoding="utf-8")
        assert "hello Arabic بصير" in content
    finally:
        for h in list(app_logger.handlers):
            if h not in original_handlers:
                app_logger.removeHandler(h)
                h.close()


def test_extract_agent_trace_details_all_four_agents():
    # 1. FinanceAgent
    fin_out = AgentOutput(
        request_id="r1",
        task_id="F1",
        agent_name="FinanceAgent",
        status="completed",
        summary="Profit margin 18.16%.",
        metrics={
            "execution_mode": "llm_tool_calling",
            "tool_execution_summary": {
                "total_calls": 2,
                "succeeded": 2,
                "failed": 0,
                "final_analysis_received": True,
                "tools_used": ["get_pnl_summary", "get_expense_breakdown"],
            },
            "pnl": {
                "gross_revenue": 79600.0,
                "net_revenue": 79600.0,
                "net_profit": 14455.0,
                "net_margin": 18.16,
            },
        },
        findings=[Finding(title="Strong Margin", description="18.16% net margin.")],
        recommendations=[Recommendation(action="Review discounts", reason="Protect margin", priority="high")],
        risks=["Expense spike risk"],
        errors=[AgentError(code="WARN_1", message="Minor caveat")],
    )
    fin_details = extract_agent_trace_details("FinanceAgent", "profit_margin_calculation", fin_out)
    assert fin_details["execution_mode"] == "llm_tool_calling"
    assert fin_details["tools_used"] == ["get_pnl_summary", "get_expense_breakdown"]
    assert fin_details["extra"]["tool_execution_summary"]["total_calls"] == 2
    assert fin_details["extra"]["pnl"]["net_profit"] == 14455.0
    assert len(fin_details["findings"]) == 1

    # 2. MarketingAgent
    mkt_out = {
        "agent_name": "MarketingAgent",
        "status": "completed",
        "summary": "Compared 5 channels.",
        "data": {
            "tool_calls": [
                {
                    "tool_call_id": "c1",
                    "tool_name": "compare_marketing_channels",
                    "arguments": {"start_date": "2017-07-01", "end_date": "2017-09-30"},
                    "result": '{"channels": []}',
                },
                {
                    "tool_call_id": "c2",
                    "tool_name": "get_campaign_performance",
                    "arguments": {"channel": "social"},
                    "result": "Error: timeout",
                },
            ],
            "final_response": "Organic and paid search led ROAS at 0.18.",
        },
    }
    mkt_details = extract_agent_trace_details("MarketingAgent", "channel_performance_comparison", mkt_out)
    assert mkt_details["tools_used"] == ["compare_marketing_channels", "get_campaign_performance"]
    assert mkt_details["tool_calls"][0]["status"] == "ok"
    assert mkt_details["tool_calls"][1]["status"].startswith("error:")
    assert "Organic and paid search" in mkt_details["extra"]["final_response_excerpt"]

    # 3. SalesAgent
    sales_out = {
        "agent_name": "SalesAgent",
        "status": "completed",
        "summary": "Upward trend.",
        "data": {
            "tool": "revenue_trends_tool",
            "result": {
                "filters": {"start_date": "2017-07-01", "end_date": "2017-09-30"},
                "direction": "upward",
                "total_orders": 120,
                "series": [{"period": "2017-07"}, {"period": "2017-08"}],
            },
        },
    }
    sales_details = extract_agent_trace_details("SalesAgent", "sales_performance_analysis", sales_out)
    assert sales_details["tools_used"] == ["revenue_trends_tool"]
    assert sales_details["extra"]["filters"]["start_date"] == "2017-07-01"
    assert sales_details["extra"]["result_stats"]["series_count"] == 2
    assert sales_details["extra"]["result_stats"]["direction"] == "upward"

    # 4. InventoryAgent
    inv_out = {
        "agent_name": "InventoryAgent",
        "status": "completed",
        "summary": "5 warehouses checked.",
        "data": {
            "record_count": 3811,
            "as_of_date": "2018-09-03",
            "warehouse_results": [{"id": "WH-1"}, {"id": "WH-2"}],
        },
    }
    inv_details = extract_agent_trace_details("InventoryAgent", "warehouse_capacity_analysis", inv_out)
    assert inv_details["tools_used"] == ["warehouse_capacity_analysis_tool"]
    assert inv_details["extra"]["record_count"] == 3811
    assert inv_details["extra"]["as_of_date"] == "2018-09-03"
    assert inv_details["extra"]["result_counts"]["warehouse_results"] == 2


def test_workflow_trace_logger_captures_arabic_internal_logs_and_cleans_up(tmp_path):
    query = "حلل أرباح الربع الثالث 2017 وقارن Marketing ROAS"
    trace = WorkflowTraceLogger(user_query=query, log_dir=tmp_path, request_id="req-arabic-1")
    log_path = trace.start()
    assert log_path.exists()

    agents_logger = logging.getLogger("app.agents")
    harness_logger = logging.getLogger("app.agents.marketing.harness")
    assert any(h is trace._handler for h in agents_logger.handlers)

    harness_logger.info("Tool execution started | tool=compare_marketing_channels")
    trace.log_task_event(
        {
            "event": "task_started",
            "task_id": "M1",
            "agent_name": "MarketingAgent",
            "capability": "channel_performance_comparison",
            "dependencies": [],
            "description": "Compare ROAS by channel",
        }
    )
    trace.log_task_event(
        {
            "event": "task_completed",
            "task_id": "M1",
            "agent_name": "MarketingAgent",
            "status": "completed",
            "duration_s": 1.25,
            "tools_used": ["compare_marketing_channels"],
            "summary": "Organic led ROAS.",
        }
    )
    trace.log_node_completed(
        "execute_agents",
        {
            "agent_results": {
                "M1": {
                    "agent_name": "MarketingAgent",
                    "status": "completed",
                    "summary": "Organic led ROAS.",
                    "data": {
                        "tool_calls": [
                            {
                                "tool_name": "compare_marketing_channels",
                                "arguments": {"start_date": "2017-07-01"},
                                "result": "ok",
                            }
                        ]
                    },
                }
            }
        },
        {
            "request_id": "req-arabic-1",
            "execution_plan": [
                {
                    "task_id": "M1",
                    "required_capability": "channel_performance_comparison",
                }
            ],
        },
    )
    trace.finish(
        final_state={
            "request_id": "req-arabic-1",
            "final_response_data": {"workflow_status": "completed"},
            "agent_results": {"M1": {"status": "completed"}},
        }
    )

    # Scoped handler must be detached after finish
    assert all(h is not trace._handler for h in agents_logger.handlers)
    harness_logger.info("AFTER_FINISH_SHOULD_NOT_APPEAR")

    content = log_path.read_text(encoding="utf-8")
    assert query in content
    assert "Tool execution started | tool=compare_marketing_channels" in content
    assert "Compare ROAS by channel" in content
    assert "duration=1.25s" in content
    assert "compare_marketing_channels" in content
    assert "workflow_status : completed" in content
    assert "AFTER_FINISH_SHOULD_NOT_APPEAR" not in content


def test_list_and_read_run_logs_and_reject_traversal(tmp_path):
    t1 = WorkflowTraceLogger(user_query="First query", log_dir=tmp_path, request_id="first-111")
    p1 = t1.start()
    t1.finish(final_state={"request_id": "first-111", "final_response_data": {"workflow_status": "partial"}})

    time.sleep(0.02)
    t2 = WorkflowTraceLogger(user_query="Second query", log_dir=tmp_path, request_id="second-222")
    p2 = t2.start()
    t2.finish(final_state={"request_id": "second-222", "final_response_data": {"workflow_status": "completed"}})

    logs = list_run_logs(log_dir=tmp_path)
    assert len(logs) == 2
    assert logs[0]["filename"] == p2.name
    assert logs[0]["workflow_status"] == "completed"
    assert logs[0]["user_query"] == "Second query"
    assert logs[1]["filename"] == p1.name
    assert logs[1]["workflow_status"] == "partial"

    assert "Second query" in (read_run_log(p2.name, log_dir=tmp_path) or "")
    assert read_run_log("../secret.log", log_dir=tmp_path) is None
    assert read_run_log("..\\secret.log", log_dir=tmp_path) is None
    assert read_run_log("sub/file.log", log_dir=tmp_path) is None
    assert read_run_log("notes.txt", log_dir=tmp_path) is None
    assert read_run_log("missing_file.log", log_dir=tmp_path) is None


def test_execution_coordinator_emits_enriched_events(monkeypatch):
    events = []
    request = BusinessRequest(
        user_query="Check warehouse capacity",
        objective="Check capacity",
        departments=["Inventory"],
    )
    task = Task(
        task_id="I1",
        description="Inspect warehouse storage utilization",
        required_capability="warehouse_capacity_analysis",
        assigned_agent="InventoryAgent",
        dependencies=[],
    )

    def fake_executor(agent_input):
        return AgentOutput(
            request_id=agent_input.request_id,
            task_id=agent_input.task_id,
            agent_name="InventoryAgent",
            status="completed",
            summary="5 warehouses checked.",
            data={"record_count": 100},
        )

    monkeypatch.setattr(execution_coordinator, "get_agent_executor", lambda name: fake_executor)

    execution_coordinator.execute_tasks(
        tasks=[task],
        request=request,
        request_id="req-enrich-1",
        on_task_event=events.append,
    )

    started = [e for e in events if e["event"] == "task_started"][0]
    completed = [e for e in events if e["event"] == "task_completed"][0]
    assert started["description"] == "Inspect warehouse storage utilization"
    assert isinstance(completed["duration_s"], float)
    assert completed["tools_used"] == ["warehouse_capacity_analysis_tool"]


def test_agent_logger_writes_all_stages_to_execution_and_run_logs(tmp_path):
    app_logger = logging.getLogger("app")
    original_handlers = list(app_logger.handlers)
    trace = WorkflowTraceLogger(
        user_query="Test AgentLogger stages",
        log_dir=tmp_path,
        request_id="req-agent-log-1",
    )
    try:
        exec_log = configure_logging(log_dir=tmp_path)
        run_log = trace.start()

        agent_log = get_agent_logger("FinanceAgent")
        assert agent_log.logger_name == "app.agents.finance_agent"

        agent_log.start(
            request_id="req-agent-log-1",
            task_id="F1",
            task_type="profit_margin_calculation",
            message="Starting finance analysis",
        )
        agent_log.stage(
            "planning",
            "Selecting tools for Q3",
            request_id="req-agent-log-1",
            task_id="F1",
        )
        agent_log.calling_tool(
            "get_pnl_summary",
            args={"start_date": "2017-07-01", "end_date": "2017-09-30"},
            request_id="req-agent-log-1",
            task_id="F1",
        )
        agent_log.tool_completed(
            "get_pnl_summary",
            duration_s=0.42,
            status="ok",
            request_id="req-agent-log-1",
            task_id="F1",
        )
        agent_log.tool_failed(
            "get_budget_variance",
            "connection lost",
            duration_s=1.1,
            request_id="req-agent-log-1",
            task_id="F1",
        )

        with agent_log.track_tool(
            "get_product_profitability",
            args={"limit": 10},
            request_id="req-agent-log-1",
            task_id="F1",
        ):
            pass

        try:
            with agent_log.track_tool("broken_tool", request_id="req-agent-log-1", task_id="F1"):
                raise RuntimeError("boom")
        except RuntimeError:
            pass

        agent_log.completed(
            status="completed",
            duration_s=2.5,
            tools_used=["get_pnl_summary", "get_product_profitability"],
            request_id="req-agent-log-1",
            task_id="F1",
        )
        agent_log.failed("timeout", duration_s=5.0, request_id="req-agent-log-1", task_id="F2")
        agent_log.blocked(["F2"], request_id="req-agent-log-1", task_id="F3")
        agent_log.message("Custom note with عربي", stage="synthesis", request_id="req-agent-log-1")
        log_agent_message("Sales Agent", "Quick one-liner", stage="routing", task_id="S1")

        trace.finish(final_state={"request_id": "req-agent-log-1"})
        for h in app_logger.handlers:
            if getattr(h, "_baseer_handler", False):
                h.flush()

        exec_text = exec_log.read_text(encoding="utf-8")
        run_text = run_log.read_text(encoding="utf-8")

        expected_snippets = [
            "FinanceAgent started",
            "FinanceAgent [planning] Selecting tools for Q3",
            "FinanceAgent calling tool 'get_pnl_summary'",
            "FinanceAgent tool 'get_pnl_summary' completed",
            "FinanceAgent tool 'get_budget_variance' failed",
            "FinanceAgent calling tool 'get_product_profitability'",
            "FinanceAgent tool 'get_product_profitability' completed",
            "FinanceAgent calling tool 'broken_tool'",
            "FinanceAgent tool 'broken_tool' failed",
            "FinanceAgent completed",
            "FinanceAgent failed",
            "FinanceAgent blocked",
            "FinanceAgent [synthesis] Custom note with عربي",
            "Sales Agent [routing] Quick one-liner",
        ]
        for snippet in expected_snippets:
            assert snippet in exec_text, f"Missing in exec log: {snippet}"
            assert snippet in run_text, f"Missing in run log: {snippet}"
    finally:
        trace.finish(final_state={"request_id": "req-agent-log-1"})
        for h in list(app_logger.handlers):
            if h not in original_handlers:
                app_logger.removeHandler(h)
                h.close()


def test_execution_coordinator_logs_lifecycle_without_duplicating_run_trace(tmp_path, monkeypatch):
    app_logger = logging.getLogger("app")
    original_handlers = list(app_logger.handlers)
    trace = WorkflowTraceLogger(
        user_query="Test lifecycle logging",
        log_dir=tmp_path,
        request_id="req-life-1",
    )
    try:
        exec_log = configure_logging(log_dir=tmp_path)
        run_log = trace.start()

        request = BusinessRequest(
            user_query="Check inventory then finance",
            objective="Check inventory then finance",
            departments=["Inventory", "Finance"],
        )
        t_inv = Task(
            task_id="I1",
            description="Inspect warehouse storage",
            required_capability="warehouse_capacity_analysis",
            assigned_agent="InventoryAgent",
            dependencies=[],
        )
        t_fail = Task(
            task_id="F1",
            description="Run finance check",
            required_capability="profit_margin_calculation",
            assigned_agent="FinanceAgent",
            dependencies=[],
        )
        t_blocked = Task(
            task_id="F2",
            description="Follow-up finance step",
            required_capability="budget_monitoring",
            assigned_agent="FinanceAgent",
            dependencies=["F1"],
        )

        def fake_executor(agent_input):
            if agent_input.task_id == "F1":
                raise RuntimeError("db down")
            return AgentOutput(
                request_id=agent_input.request_id,
                task_id=agent_input.task_id,
                agent_name="InventoryAgent",
                status="completed",
                summary="Checked warehouses.",
                data={"record_count": 50},
            )

        monkeypatch.setattr(execution_coordinator, "get_agent_executor", lambda name: fake_executor)

        execution_coordinator.execute_tasks(
            tasks=[t_inv, t_fail, t_blocked],
            request=request,
            request_id="req-life-1",
            on_task_event=trace.log_task_event,
        )

        trace.finish(final_state={"request_id": "req-life-1"})
        for h in app_logger.handlers:
            if getattr(h, "_baseer_handler", False):
                h.flush()

        exec_text = exec_log.read_text(encoding="utf-8")
        run_text = run_log.read_text(encoding="utf-8")

        # All 4 lifecycle signals appear uniformly in baseer_execution.log
        assert "InventoryAgent started" in exec_text
        assert "InventoryAgent [tools] used ['warehouse_capacity_analysis_tool']" in exec_text
        assert "InventoryAgent completed" in exec_text
        assert "FinanceAgent failed" in exec_text
        assert "FinanceAgent blocked" in exec_text

        # Orchestrator lifecycle logs do NOT duplicate as [INTERNAL] inside runs/*.log
        assert "[INTERNAL]" not in run_text
        assert "[TASK STARTED] I1 -> InventoryAgent" in run_text
        assert "[TASK COMPLETED] I1 -> InventoryAgent" in run_text
        assert "[TASK FAILED] F1 -> FinanceAgent" in run_text
        assert "[TASK BLOCKED] F2 -> FinanceAgent" in run_text
    finally:
        trace.finish(final_state={"request_id": "req-life-1"})
        for h in list(app_logger.handlers):
            if h not in original_handlers:
                app_logger.removeHandler(h)
                h.close()


def test_marketing_agent_logs_all_stages(tmp_path, monkeypatch):
    from langchain_core.messages import AIMessage
    from pydantic import BaseModel

    from app.agents.marketing import harness as harness_mod
    from app.agents.marketing.agent import MarketingAgent
    from app.contracts.agent_input import AgentInput

    if not hasattr(harness_mod.MarketingAgentHarness, "_extract_reasoning_text"):
        pytest.skip("MarketingAgent deep reasoning logging is only enabled locally.")

    class _FakeArgs(BaseModel):
        start_date: str = ""
        end_date: str = ""

    class _FakeToolDef:
        name = "compare_marketing_channels"
        description = "Compare marketing channels"
        input_schema = _FakeArgs

        @staticmethod
        def function(start_date: str = "", end_date: str = ""):
            return {"channels": [{"name": "organic", "roas": 0.18}]}

    class _FakeBoundLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="Extracted Q3 2017 date range (2017-07-01 to 2017-09-30) to compare channel ROAS.",
                    additional_kwargs={
                        "reasoning_content": "Need channel spend and revenue to compute ROAS."
                    },
                    tool_calls=[
                        {
                            "id": "tc-1",
                            "name": "compare_marketing_channels",
                            "args": {"start_date": "2017-07-01", "end_date": "2017-09-30"},
                        }
                    ],
                )
            return AIMessage(content="Organic led ROAS at 0.18.")

    class _FakeStructuredLLM:
        def invoke(self, messages):
            return AgentOutput(
                request_id="req-mkt-log",
                task_id="M1",
                agent_name="MarketingAgent",
                status="completed",
                summary="Organic led ROAS at 0.18.",
                findings=[Finding(title="Organic Leads", description="ROAS 0.18")],
                metrics={"top_roas": 0.18},
            )

    class _FakeLLM:
        def bind_tools(self, tools):
            return _FakeBoundLLM()

        def with_structured_output(self, schema, method=None):
            return _FakeStructuredLLM()

    monkeypatch.setattr(harness_mod, "get_tool_definition", lambda name: _FakeToolDef())

    app_logger = logging.getLogger("app")
    original_handlers = list(app_logger.handlers)
    trace = WorkflowTraceLogger(
        user_query="Compare marketing ROAS",
        log_dir=tmp_path,
        request_id="req-mkt-log",
    )
    try:
        exec_log = configure_logging(log_dir=tmp_path)
        run_log = trace.start()

        agent = MarketingAgent(llm=_FakeLLM())
        agent_input = AgentInput(
            request_id="req-mkt-log",
            task_id="M1",
            agent_name="MarketingAgent",
            task_type="channel_performance_comparison",
            task_description="Compare Q3 2017 channel ROAS",
            objective="Compare channel ROAS",
            user_request="Compare Q3 2017 channel ROAS",
            context={"start_date": "2017-07-01", "end_date": "2017-09-30"},
        )
        result = agent.run(agent_input)
        assert result.status == "completed"

        trace.finish(final_state={"request_id": "req-mkt-log"})
        for h in app_logger.handlers:
            if getattr(h, "_baseer_handler", False):
                h.flush()

        exec_text = exec_log.read_text(encoding="utf-8")
        run_text = run_log.read_text(encoding="utf-8")

        expected_stages = [
            "MarketingAgent started",
            "MarketingAgent [harness]",
            "MarketingAgent [input_params] received parameters",
            '"start_date": "2017-07-01"',
            '"end_date": "2017-09-30"',
            "MarketingAgent [tool_selection]",
            "MarketingAgent [reasoning]",
            "MarketingAgent [llm_thinking] LLM iteration 1",
            "MarketingAgent [reasoning] (step 1)",
            "Need channel spend and revenue to compute ROAS.",
            "Extracted Q3 2017 date range (2017-07-01 to 2017-09-30) to compare channel ROAS.",
            "MarketingAgent [llm_decision] LLM iteration 1: requested tools ['compare_marketing_channels']",
            "MarketingAgent [extracted_params] LLM iteration 1 extracted tool parameters",
            "MarketingAgent calling tool 'compare_marketing_channels'",
            "MarketingAgent tool 'compare_marketing_channels' completed",
            "result=channels_count=1",
            "MarketingAgent [llm_thinking] LLM iteration 2",
            "MarketingAgent [llm_decision] LLM iteration 2: generated final analysis response",
            "MarketingAgent [reasoning] (step 2) Final synthesis: Organic led ROAS at 0.18.",
            "MarketingAgent [harness_completed]",
            "MarketingAgent [formatting]",
            "MarketingAgent [structured_output]",
            "Organic Leads",
            '"top_roas": 0.18',
            "MarketingAgent completed",
        ]
        for snippet in expected_stages:
            assert snippet in exec_text, f"Missing in exec log: {snippet}"
            assert snippet in run_text, f"Missing in run log: {snippet}"
    finally:
        trace.finish(final_state={"request_id": "req-mkt-log"})
        for h in list(app_logger.handlers):
            if h not in original_handlers:
                app_logger.removeHandler(h)
                h.close()


def test_marketing_harness_extract_reasoning_text_thinking_blocks():
    from langchain_core.messages import AIMessage

    from app.agents.marketing.harness import MarketingAgentHarness

    if not hasattr(MarketingAgentHarness, "_extract_reasoning_text"):
        pytest.skip("MarketingAgent deep reasoning logging is only enabled locally.")

    msg = AIMessage(
        content=[
            {"type": "thinking", "thinking": "Step A: inspect channel spend."},
            {"type": "reasoning", "text": "Step B: compare against revenue."},
            {"type": "text", "text": "Final answer text"},
        ],
        response_metadata={"reasoning": "Metadata reasoning note."},
    )
    extracted = MarketingAgentHarness._extract_reasoning_text(msg)
    assert "Metadata reasoning note." in extracted
    assert "Step A: inspect channel spend." in extracted
    assert "Step B: compare against revenue." in extracted
    # No tool_calls present, so plain final text block should NOT be duplicated as reasoning
    assert "Final answer text" not in extracted
