import ast
import json
from pathlib import Path
import tempfile
import unittest

from langchain_core.messages import AIMessage

from app.agents.inventory.agent import InventoryAgent
from app.agents.inventory.evaluation.run_evaluation import (
    PreflightStatus,
    evaluate_preflight_rule,
    format_evaluation_summary,
    run_evaluation,
)
from app.agents.inventory.evaluation.scenarios import (
    EVALUATION_SCENARIOS,
    _DeterministicFakeLLM,
    _FakeInventoryRepo,
    _build_offline_tools,
    get_scenarios_for_mode,
    validate_capability_data_sanity,
)
from app.agents.inventory.graph import build_inventory_graph
from app.contracts.agent_output import AgentOutput


class _RoutingFakeLLM:
    """Fake LLM for live-mode runner unit tests that routes by task_type in prompt."""

    def __init__(self, *, override_tool: str | None = None, include_usage: bool = True):
        self.override_tool = override_tool
        self.include_usage = include_usage
        self.call_count = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.call_count += 1
        human_content = str(messages[-1].content)
        chosen_tool = self.override_tool
        if chosen_tool is None:
            for cap, tool_name in InventoryAgent.CAPABILITY_TO_TOOL.items():
                if f'"task_type": "{cap}"' in human_content:
                    chosen_tool = tool_name
                    break

        kwargs = {}
        if self.include_usage:
            kwargs["usage_metadata"] = {
                "input_tokens": 500,
                "output_tokens": 40,
                "total_tokens": 540,
            }

        if chosen_tool:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": chosen_tool,
                        "args": {},
                        "id": f"sim_live_{self.call_count}",
                        "type": "tool_call",
                    }
                ],
                **kwargs,
            )
        return AIMessage(content="No tool called.", **kwargs)


class TestInventoryEvaluation(unittest.TestCase):

    def test_scenario_matrix_counts_and_preflight_rules(self):
        offline = get_scenarios_for_mode("offline")
        live = get_scenarios_for_mode("live")

        self.assertEqual(len(EVALUATION_SCENARIOS), 17)
        self.assertEqual(len(offline), 17)
        self.assertEqual(len(live), 12)

        live_groq_calls = sum(1 for sc in live if sc.expects_llm_call)
        self.assertEqual(live_groq_calls, 11)

        by_id = {sc.scenario_id: sc for sc in EVALUATION_SCENARIOS}
        self.assertEqual(
            by_id["CAP08_REPLENISHMENT"].preflight_rule,
            "products_and_warehouses_non_empty",
        )
        self.assertEqual(
            by_id["DISAMB_REPLENISH_NOT_REORDER"].preflight_rule,
            "products_and_warehouses_non_empty",
        )
        self.assertEqual(
            by_id["CAP07_WAREHOUSE_CAPACITY"].preflight_rule,
            "warehouses_non_empty",
        )
        self.assertEqual(
            by_id["DISAMB_CAPACITY_NOT_RISK"].preflight_rule,
            "warehouses_non_empty",
        )
        self.assertEqual(
            by_id["GUARD_UNSUPPORTED_TASK"].preflight_rule,
            "none",
        )
        self.assertFalse(by_id["GUARD_UNSUPPORTED_TASK"].expects_llm_call)

        core_caps = {
            sc.task_type for sc in EVALUATION_SCENARIOS if sc.group == "core"
        }
        self.assertEqual(core_caps, set(InventoryAgent.CAPABILITY_TO_TOOL.keys()))

    def test_cap8_preflight_boolean_condition_rejects_snapshots_alone(self):
        # snapshot_count > 0 MUST NOT satisfy products_and_warehouses_non_empty
        ok, reason = evaluate_preflight_rule(
            "products_and_warehouses_non_empty",
            PreflightStatus(
                db_reachable=True,
                snapshot_count=100,
                warehouse_count=2,
                product_count=0,
            ),
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "no_products")

        ok, reason = evaluate_preflight_rule(
            "products_and_warehouses_non_empty",
            PreflightStatus(
                db_reachable=True,
                snapshot_count=100,
                warehouse_count=0,
                product_count=10,
            ),
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "no_warehouses")

        ok, reason = evaluate_preflight_rule(
            "products_and_warehouses_non_empty",
            PreflightStatus(
                db_reachable=True,
                snapshot_count=100,
                warehouse_count=0,
                product_count=0,
            ),
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "no_products_and_no_warehouses")

        # product_count > 0 AND warehouse_count > 0 satisfies precondition even with 0 snapshots
        ok, reason = evaluate_preflight_rule(
            "products_and_warehouses_non_empty",
            PreflightStatus(
                db_reachable=True,
                snapshot_count=0,
                warehouse_count=2,
                product_count=5,
            ),
        )
        self.assertTrue(ok)
        self.assertIsNone(reason)

    def test_offline_evaluation_runs_all_17_scenarios_and_separates_modes(self):
        report = run_evaluation(mode="offline", save_report=False)

        self.assertEqual(report["mode"], "offline")
        counts = report["scenario_counts"]
        self.assertEqual(counts["total_configured"], 17)
        self.assertEqual(counts["evaluated"], 17)
        self.assertEqual(counts["not_evaluated"], 0)
        self.assertEqual(counts["passed"], 17)
        self.assertEqual(counts["failed"], 0)
        self.assertEqual(counts["expected_live_groq_calls"], 0)
        self.assertIsNone(report["preflight"])

        metrics = report["metrics"]
        self.assertIsNone(metrics["live_llm_tool_selection"])
        self.assertEqual(metrics["offline_simulated_routing"]["passed"], 14)
        self.assertEqual(metrics["offline_simulated_routing"]["evaluated"], 14)
        self.assertEqual(metrics["offline_simulated_routing"]["not_evaluated"], 3)
        self.assertEqual(metrics["contract_validity"]["passed"], 17)
        self.assertEqual(metrics["contract_validity"]["evaluated"], 17)
        self.assertEqual(metrics["execution_validity"]["passed"], 17)
        self.assertEqual(metrics["execution_validity"]["evaluated"], 17)
        self.assertEqual(metrics["data_sanity"]["passed"], 14)
        self.assertEqual(metrics["data_sanity"]["evaluated"], 14)
        self.assertEqual(metrics["data_sanity"]["not_evaluated"], 3)
        self.assertEqual(metrics["guardrail_check"]["passed"], 1)
        self.assertEqual(metrics["guardrail_check"]["evaluated"], 1)
        self.assertEqual(metrics["guardrail_check"]["not_evaluated"], 16)
        self.assertEqual(metrics["token_usage"]["source"], "offline_simulated")

        by_id = {row["scenario_id"]: row for row in report["scenarios"]}
        guard = by_id["GUARD_UNSUPPORTED_TASK"]
        self.assertEqual(guard["graph_invocations"], 0)
        self.assertEqual(guard["fake_llm_calls"], 0)
        self.assertEqual(guard["checks"]["guardrail_check"]["status"], "passed")

        edge_llm = by_id["EDGE_LLM_API_FAILURE"]
        self.assertEqual(edge_llm["actual_status"], "failed")
        self.assertIn("LLM_API_ERROR", edge_llm["error_codes"])
        self.assertEqual(edge_llm["checks"]["contract_validity"]["status"], "passed")
        self.assertEqual(edge_llm["checks"]["data_sanity"]["status"], "not_evaluated")

        edge_partial = by_id["EDGE_PARTIAL_NO_TOOL"]
        self.assertEqual(edge_partial["actual_status"], "partial")
        self.assertIn("CAPABILITY_NOT_EXECUTED", edge_partial["error_codes"])
        self.assertEqual(edge_partial["checks"]["data_sanity"]["status"], "not_evaluated")

        summary_text = format_evaluation_summary(report)
        self.assertIn("OFFLINE MODE", summary_text)
        self.assertIn("Offline Simulated Routing (Not Real LLM)", summary_text)

    def test_live_preflight_db_unreachable_marks_db_scenarios_not_evaluated(self):
        repo = _FakeInventoryRepo()
        fake_llm = _RoutingFakeLLM()
        tools = _build_offline_tools(repo)

        def make_agent():
            return InventoryAgent(
                graph=build_inventory_graph(llm=fake_llm, tools=tools)
            )

        sleeps: list[float] = []
        report = run_evaluation(
            mode="live",
            save_report=False,
            preflight_checker=lambda: PreflightStatus(
                db_reachable=False,
                error="OperationalError: connection refused",
            ),
            live_agent_factory=make_agent,
            sleep_fn=sleeps.append,
        )

        self.assertEqual(report["scenario_counts"]["total_configured"], 12)
        self.assertEqual(report["scenario_counts"]["evaluated"], 1)
        self.assertEqual(report["scenario_counts"]["not_evaluated"], 11)
        self.assertEqual(report["scenario_counts"]["passed"], 1)
        self.assertEqual(report["scenario_counts"]["failed"], 0)
        self.assertEqual(report["scenario_counts"]["actual_graph_invocations"], 0)
        self.assertEqual(fake_llm.call_count, 0)
        self.assertEqual(sleeps, [])

        by_id = {row["scenario_id"]: row for row in report["scenarios"]}
        self.assertEqual(by_id["GUARD_UNSUPPORTED_TASK"]["overall_outcome"], "passed")
        self.assertEqual(
            by_id["CAP01_STOCK_LEVEL"]["overall_outcome"], "not_evaluated"
        )
        self.assertIn(
            "database_unreachable",
            by_id["CAP01_STOCK_LEVEL"]["not_evaluated_reason"],
        )

    def test_live_preflight_partial_data_only_skips_unmet_scenarios(self):
        repo = _FakeInventoryRepo()
        fake_llm = _RoutingFakeLLM()
        tools = _build_offline_tools(repo)

        report = run_evaluation(
            mode="live",
            save_report=False,
            preflight_checker=lambda: PreflightStatus(
                db_reachable=True,
                snapshot_count=0,
                warehouse_count=2,
                product_count=3,
            ),
            live_agent_factory=lambda: InventoryAgent(
                graph=build_inventory_graph(llm=fake_llm, tools=tools)
            ),
            sleep_fn=lambda _: None,
        )

        by_id = {row["scenario_id"]: row for row in report["scenarios"]}
        # 7 snapshot-dependent scenarios must be not_evaluated
        for sid in (
            "CAP01_STOCK_LEVEL",
            "CAP02_STOCKOUT",
            "CAP03_OVERSTOCK",
            "CAP04_TURNOVER",
            "CAP05_REORDER_POINT",
            "CAP06_RISK_ASSESSMENT",
            "DISAMB_REORDER_NOT_REPLENISH",
        ):
            self.assertEqual(by_id[sid]["overall_outcome"], "not_evaluated")
            self.assertEqual(
                by_id[sid]["not_evaluated_reason"], "no_inventory_snapshots"
            )

        # Warehouse, replenishment, and guardrail scenarios are evaluated
        for sid in (
            "CAP07_WAREHOUSE_CAPACITY",
            "DISAMB_CAPACITY_NOT_RISK",
            "CAP08_REPLENISHMENT",
            "DISAMB_REPLENISH_NOT_REORDER",
            "GUARD_UNSUPPORTED_TASK",
        ):
            self.assertEqual(by_id[sid]["overall_outcome"], "passed")

        self.assertEqual(report["scenario_counts"]["evaluated"], 5)
        self.assertEqual(report["scenario_counts"]["not_evaluated"], 7)

    def test_metric_independence_wrong_tool_marks_data_sanity_not_evaluated(self):
        repo = _FakeInventoryRepo()
        wrong_llm = _RoutingFakeLLM(override_tool="reorder_point_monitoring_tool")
        tools = _build_offline_tools(repo)

        report = run_evaluation(
            mode="live",
            scenario_ids=["CAP08_REPLENISHMENT"],
            save_report=False,
            preflight_checker=lambda: PreflightStatus(
                db_reachable=True,
                snapshot_count=10,
                warehouse_count=2,
                product_count=3,
            ),
            live_agent_factory=lambda: InventoryAgent(
                graph=build_inventory_graph(llm=wrong_llm, tools=tools)
            ),
            sleep_fn=lambda _: None,
        )

        row = report["scenarios"][0]
        self.assertEqual(row["checks"]["tool_selection"]["status"], "failed")
        self.assertEqual(
            row["checks"]["tool_selection"]["reason"], "wrong_tool_selected"
        )
        # Contract is still valid (AgentOutput with TASK_TOOL_MISMATCH)
        self.assertEqual(row["checks"]["contract_validity"]["status"], "passed")
        self.assertEqual(row["checks"]["execution_validity"]["status"], "failed")
        # Data sanity MUST be not_evaluated, NOT failed!
        self.assertEqual(row["checks"]["data_sanity"]["status"], "not_evaluated")
        self.assertEqual(
            row["checks"]["data_sanity"]["reason"], "wrong_tool_selected"
        )
        self.assertEqual(report["metrics"]["data_sanity"]["failed"], 0)
        self.assertEqual(report["metrics"]["data_sanity"]["evaluated"], 0)
        self.assertEqual(report["metrics"]["data_sanity"]["not_evaluated"], 1)

    def test_live_mode_pacing_and_guardrail_mechanistic_zero_invocations(self):
        repo = _FakeInventoryRepo()
        fake_llm = _RoutingFakeLLM(include_usage=False)
        tools = _build_offline_tools(repo)
        sleeps: list[float] = []

        report = run_evaluation(
            mode="live",
            batch_size=3,
            cooldown_seconds=65.0,
            save_report=False,
            preflight_checker=lambda: PreflightStatus(
                db_reachable=True,
                snapshot_count=10,
                warehouse_count=2,
                product_count=3,
            ),
            live_agent_factory=lambda: InventoryAgent(
                graph=build_inventory_graph(llm=fake_llm, tools=tools)
            ),
            sleep_fn=sleeps.append,
        )

        self.assertEqual(report["mode"], "live")
        self.assertEqual(report["scenario_counts"]["total_configured"], 12)
        self.assertEqual(report["scenario_counts"]["evaluated"], 12)
        self.assertEqual(report["scenario_counts"]["passed"], 12)
        self.assertEqual(report["scenario_counts"]["expected_live_groq_calls"], 11)
        self.assertEqual(report["scenario_counts"]["actual_graph_invocations"], 11)
        self.assertEqual(fake_llm.call_count, 11)
        # 11 LLM calls with batch_size=3 => sleeps after calls 3, 6, 9 (3 sleeps)
        self.assertEqual(sleeps, [65.0, 65.0, 65.0])

        metrics = report["metrics"]
        self.assertIsNone(metrics["offline_simulated_routing"])
        self.assertEqual(metrics["live_llm_tool_selection"]["passed"], 11)
        self.assertEqual(metrics["live_llm_tool_selection"]["evaluated"], 11)
        self.assertEqual(metrics["live_llm_tool_selection"]["not_evaluated"], 1)
        self.assertEqual(metrics["guardrail_check"]["passed"], 1)
        self.assertEqual(metrics["token_usage"]["source"], "groq_actual")

    def test_guardrail_fails_if_graph_is_invoked_even_without_token_usage(self):
        repo = _FakeInventoryRepo()
        fake_llm = _RoutingFakeLLM(override_tool=None, include_usage=False)
        tools = _build_offline_tools(repo)

        class _LeakyGuardrailAgent(InventoryAgent):
            """Simulated broken agent that calls graph even for unsupported tasks."""

            def run(self, agent_input):
                # Deliberately invokes graph without token usage metadata
                self.graph.invoke({"agent_input": agent_input, "messages": []})
                return super().run(agent_input)

        report = run_evaluation(
            mode="live",
            scenario_ids=["GUARD_UNSUPPORTED_TASK"],
            save_report=False,
            preflight_checker=lambda: PreflightStatus(db_reachable=True),
            live_agent_factory=lambda: _LeakyGuardrailAgent(
                graph=build_inventory_graph(llm=fake_llm, tools=tools)
            ),
            sleep_fn=lambda _: None,
        )

        row = report["scenarios"][0]
        self.assertIsNone(row["token_usage"])
        self.assertEqual(row["graph_invocations"], 1)
        self.assertEqual(row["checks"]["guardrail_check"]["status"], "failed")
        self.assertEqual(report["metrics"]["guardrail_check"]["failed"], 1)

    def test_report_persistence_writes_valid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "eval_out.json"
            report = run_evaluation(
                mode="offline",
                scenario_ids=["CAP01_STOCK_LEVEL", "GUARD_UNSUPPORTED_TASK"],
                output_path=report_path,
                save_report=True,
            )
            self.assertTrue(report_path.exists())
            loaded = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["run_id"], report["run_id"])
            self.assertEqual(loaded["scenario_counts"]["evaluated"], 2)

    def test_evaluation_modules_do_not_import_unittest(self):
        eval_dir = (
            Path(__file__).resolve().parents[2] / "evaluation"
        )
        for py_file in eval_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            imported_names = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported_names.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_names.add(node.module.split(".")[0])
            self.assertNotIn(
                "unittest",
                imported_names,
                f"{py_file.name} must not import unittest (breaks live JSONL logging).",
            )

    def test_data_sanity_validators_catch_invariant_violations(self):
        by_id = {sc.scenario_id: sc for sc in EVALUATION_SCENARIOS}

        # Risk assessment: duplicate risk_level key + bad critical floor score
        bad_risk_output = AgentOutput(
            request_id="req-1",
            task_id="task-1",
            agent_name="inventory_agent",
            status="completed",
            summary="Risk done.",
            data={
                "record_count": 1,
                "risk_results": [
                    {
                        "product_id": "P1",
                        "warehouse_id": "WH1",
                        "status": "critical",
                        "risk_level": "critical",
                        "weighted_risk_score": 40.0,
                        "overall_risk_score": 60.0,
                        "critical_floor_applied": True,
                        "critical_dimension_detected": True,
                    }
                ],
                "warehouse_capacity_summary": [
                    {"warehouse_id": "WH1", "scope": "product_level"}
                ],
            },
            metrics={
                "record_count": 1,
                "critical_count": 1,
                "high_count": 0,
                "medium_count": 0,
                "low_count": 0,
                "insufficient_data_count": 0,
            },
            assumptions=["Assumed 30d window."],
        )
        ok, violations = validate_capability_data_sanity(
            by_id["CAP06_RISK_ASSESSMENT"], bad_risk_output
        )
        self.assertFalse(ok)
        self.assertTrue(any("risk_level" in v for v in violations))
        self.assertTrue(any("75.0" in v for v in violations))
        self.assertTrue(any("warehouse_level" in v for v in violations))

        # Replenishment: insufficient_data with replenishment_required=False
        bad_repl_output = AgentOutput(
            request_id="req-2",
            task_id="task-2",
            agent_name="inventory_agent",
            status="completed",
            summary="Replenishment done.",
            data={
                "record_count": 1,
                "replenishment_results": [
                    {
                        "product_id": "P1",
                        "warehouse_id": "WH1",
                        "status": "insufficient_data",
                        "replenishment_required": False,
                        "recommended_replenishment_quantity": None,
                        "quantity_complete": False,
                        "estimated_replenishment_cost": None,
                        "required_volume_m3": None,
                        "insufficient_data_reason": None,
                    }
                ],
                "warehouse_replenishment_summary": [
                    {
                        "warehouse_id": "WH1",
                        "warehouse_projected_data_complete": False,
                        "projected_available_capacity_m3": None,
                        "total_required_volume_m3": None,
                        "capacity_feasible": True,
                    }
                ],
            },
            metrics={
                "record_count": 1,
                "incomplete_quantity_items": 1,
                "incomplete_cost_items": 0,
                "incomplete_volume_items": 0,
                "total_recommended_units": 50,
                "total_estimated_cost": None,
                "total_required_volume_m3": None,
            },
            assumptions=["Assumed 30d window."],
        )
        ok, violations = validate_capability_data_sanity(
            by_id["CAP08_REPLENISHMENT"], bad_repl_output
        )
        self.assertFalse(ok)
        self.assertTrue(any("replenishment_required=None" in v for v in violations))
        self.assertTrue(any("total_recommended_units" in v for v in violations))
        self.assertTrue(any("capacity_feasible must be None" in v for v in violations))


if __name__ == "__main__":
    unittest.main()
