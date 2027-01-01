"""
Unit and mechanistic verification tests for Phase 2 Business Accuracy
Evaluation of the standalone Inventory Agent.

Verifies:
1. Real production Services and Tools are executed through InventoryAgent ->
   LangGraph -> ToolNode (spies via ``wraps=...`` on all 8 Service entry methods).
2. Ground truth (``business_accuracy_scenarios.py``) and validators
   (``business_accuracy_validators.py``) never import or call production
   Services, Repositories, Tools, or DB modules (AST audit).
3. Zero production DB access and zero environment credentials required
   (unsets ``DATABASE_URL`` / ``GROQ_API_KEY`` and patches ``get_db_engine``
   plus all 8 production Repositories to raise ``AssertionError``).
4. Deterministic repeatability across repeated runs.
5. All 8 mutation-sensitivity categories (zero production code modifications).
6. Exact Revision 9 counts, scope separation (capability ``data`` payload leaf
   totals vs. outer ``AgentOutput`` envelope), and honest detection of genuine
   floating-point boundary discrepancies on unmodified production code.
"""

from __future__ import annotations

import ast
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from app.agents.inventory.evaluation.business_accuracy_scenarios import (
    CANONICAL_RECOMMENDATIONS,
    get_all_executions,
    get_all_subcases,
    get_parent_scenario_ids,
)
from app.agents.inventory.evaluation.business_accuracy_validators import (
    OUTER_AGENT_OUTPUT_ENVELOPE_FIELDS,
    validate_record_schema_and_values,
)
from app.agents.inventory.evaluation.run_business_accuracy_evaluation import (
    format_business_accuracy_summary,
    run_business_accuracy_evaluation,
)
from app.contracts.agent_output import AgentError, AgentOutput, Recommendation


_EVAL_DIR = (
    Path(__file__).resolve().parents[2] / "evaluation"
)


class TestBusinessAccuracyEvaluation(unittest.TestCase):
    """Comprehensive mechanistic, isolation, repeatability, and mutation suite."""

    # ------------------------------------------------------------------
    # 1. Exact Revision 9 Structure, Counts & Scope Separation
    # ------------------------------------------------------------------

    def test_revision_9_counts_ownership_and_payload_vs_envelope_scope(self):
        executions = get_all_executions()
        parents = get_parent_scenario_ids()
        subcases = get_all_subcases()

        self.assertEqual(len(parents), 24)
        self.assertEqual(len(executions), 27)
        self.assertEqual(len(subcases), 113)
        self.assertEqual(len(CANONICAL_RECOMMENDATIONS), 11)
        self.assertEqual(len(OUTER_AGENT_OUTPUT_ENVELOPE_FIELDS), 11)

        # Unique subcases and strict 1-to-1 execution ownership
        subcase_ids = [sc.subcase_id for sc in subcases]
        self.assertEqual(len(subcase_ids), len(set(subcase_ids)))

        opt_a_sc = [sc for sc in subcases if sc.contract_option == "option_a"]
        opt_b_sc = [sc for sc in subcases if sc.contract_option == "option_b"]
        self.assertEqual(len(opt_a_sc), 34)
        self.assertEqual(len(opt_b_sc), 79)

        report = run_business_accuracy_evaluation(
            save_report=False, run_id="counts_check"
        )
        metrics = report["metrics"]

        # Scenario & dimension totals
        self.assertEqual(metrics["scenario_level"]["total_scenarios"], 24)
        self.assertEqual(metrics["scenario_level"]["total_executions"], 27)
        self.assertEqual(
            metrics["scenario_level"]["execution_failure_scenarios"], 0
        )
        self.assertEqual(metrics["dimension_level"]["total_dimension_slots"], 120)
        self.assertEqual(
            metrics["dimension_level"]["passed_dimensions"]
            + metrics["dimension_level"]["failed_dimensions"],
            86,
        )
        self.assertEqual(
            metrics["dimension_level"]["not_evaluated_dimensions"], 34
        )
        self.assertEqual(metrics["subcase_level"]["total_subcases"], 113)

        # Exact Option A & Option B capability `data` payload leaf-field totals
        fa = metrics["field_level_capability_payload"]["option_a"]
        fb = metrics["field_level_capability_payload"]["option_b"]

        self.assertEqual(fa["scope"], "capability_data_payload_only")
        self.assertTrue(fa["excludes_outer_agent_output_envelope"])
        self.assertEqual(fa["primary_records_count"], 33)
        self.assertEqual(fa["summary_records_count"], 0)
        self.assertEqual(fa["total_expected_leaf_fields"], 369)
        self.assertEqual(fa["exact_value_leaf_fields"], 369)
        self.assertEqual(fa["schema_only_leaf_fields"], 0)
        self.assertEqual(fa["unclassified_leaf_fields"], 0)
        self.assertEqual(
            fa["field_validation_coverage"]["exact_value_validation_coverage_pct"],
            100.0,
        )

        self.assertEqual(fb["scope"], "capability_data_payload_only")
        self.assertTrue(fb["excludes_outer_agent_output_envelope"])
        self.assertEqual(fb["primary_records_count"], 82)
        self.assertEqual(fb["summary_records_count"], 12)
        self.assertEqual(fb["total_expected_leaf_fields"], 2459)
        self.assertEqual(fb["exact_value_leaf_fields"], 2297)
        self.assertEqual(fb["schema_only_leaf_fields"], 162)
        self.assertEqual(fb["passed_schema_only_leaf_fields"], 162)
        self.assertEqual(fb["unclassified_leaf_fields"], 0)
        self.assertEqual(fb["schema_compliance_rate"], 100.0)
        self.assertEqual(
            fb["field_validation_coverage"]["defined_validation_coverage_pct"],
            100.0,
        )
        self.assertEqual(
            fb["field_validation_coverage"]["exact_value_validation_coverage_pct"],
            93.41,
        )
        self.assertEqual(
            fb["field_validation_coverage"]["schema_only_validation_coverage_pct"],
            6.59,
        )

        # Outer AgentOutput Contract Validity tracked separately (11 envelope fields)
        oc = metrics["outer_agent_output_contract_validity"]
        self.assertEqual(oc["scope"], "outer_agent_output_envelope_only")
        self.assertTrue(oc["excluded_from_payload_leaf_counts"])
        self.assertEqual(oc["envelope_fields"], list(OUTER_AGENT_OUTPUT_ENVELOPE_FIELDS))
        self.assertEqual(oc["passed"], 27)
        self.assertEqual(oc["failed"], 0)
        self.assertEqual(oc["rate_pct"], 100.0)

        # All 6 previously failing discrepancies are now resolved: 100% pass across
        # all 24 parent scenarios, 27 executions, 86 evaluated dimensions, 113 subcases,
        # 369 Option A leaves, and 2,459 Option B leaves (2,297 exact + 162 schema-only).
        self.assertEqual(metrics["scenario_level"]["business_pass_scenarios"], 24)
        self.assertEqual(metrics["scenario_level"]["business_fail_scenarios"], 0)
        self.assertEqual(
            metrics["scenario_level"]["business_evaluation_pass_rate"], 100.0
        )
        self.assertEqual(metrics["dimension_level"]["passed_dimensions"], 86)
        self.assertEqual(metrics["dimension_level"]["failed_dimensions"], 0)
        self.assertEqual(metrics["dimension_level"]["business_accuracy_rate"], 100.0)
        self.assertEqual(metrics["subcase_level"]["passed_subcases"], 113)
        self.assertEqual(metrics["subcase_level"]["failed_subcases"], 0)
        self.assertEqual(metrics["subcase_level"]["subcase_accuracy_rate"], 100.0)
        self.assertEqual(fa["matched_exact_value_leaf_fields"], 369)
        self.assertEqual(fa["exact_value_accuracy_rate"], 100.0)
        self.assertEqual(fb["matched_exact_value_leaf_fields"], 2297)
        self.assertEqual(fb["exact_value_accuracy_rate"], 100.0)

        all_mismatches = [
            (ex["execution_id"], vm["record_key"], vm["field_path"])
            for ex in report["executions"]
            for vm in ex["value_mismatches"]
        ]
        all_schema_violations = [
            (ex["execution_id"], sv["record_key"], sv["field_path"])
            for ex in report["executions"]
            for sv in ex["schema_violations"]
        ]
        self.assertEqual(all_mismatches, [])
        self.assertEqual(all_schema_violations, [])

        summary_text = format_business_accuracy_summary(report)
        self.assertIn("Revision 9", summary_text)
        self.assertIn("total=2459", summary_text)
        self.assertIn("Outer AgentOutput Contract Validity", summary_text)

    def test_risk_rounding_half_to_even_convention_reconciled(self):
        # EXEC_17A P1@WH1: (65*0.25 + 40*0.15) / 0.40 = 22.25 / 0.40 = 55.625.
        # InventoryRiskService uses Python round(raw_weighted, 2) (half-to-even) -> 55.62.
        report = run_business_accuracy_evaluation(
            scenario_ids=["EXEC_17A"],
            save_report=False,
            run_id="risk_rounding_check",
        )
        ex = report["executions"][0]
        self.assertEqual(ex["outcome"], "business_pass")
        self.assertEqual(ex["value_mismatches"], [])
        sc_map = {s["subcase_id"]: s for s in ex["subcases"]}
        self.assertEqual(
            sc_map["SC_CAP06_CONF_BELOW_0_5_NO_CRIT"]["outcome"],
            "business_pass",
        )

    # ------------------------------------------------------------------
    # 2. Mechanistic Verification: Real Production Services & Tools Called
    # ------------------------------------------------------------------

    def test_real_production_services_and_tools_executed(self):
        entry_methods = {
            "stock_level_monitoring": "get_stock_levels",
            "stockout_detection": "detect_stockouts",
            "overstock_detection": "detect_overstock",
            "inventory_turnover_analysis": "analyze_turnover",
            "reorder_point_monitoring": "monitor_reorder_points",
            "inventory_risk_assessment": "assess_risks",
            "warehouse_capacity_analysis": "analyze_capacity",
            "replenishment_requirement_analysis": (
                "analyze_replenishment_requirements"
            ),
        }
        spies: dict[str, list[MagicMock]] = {cap: [] for cap in entry_methods}

        def _spy_wrapper(cap: str, service):
            method_name = entry_methods[cap]
            orig_method = getattr(service, method_name)
            spy = MagicMock(wraps=orig_method)
            setattr(service, method_name, spy)
            spies[cap].append(spy)
            return service

        report = run_business_accuracy_evaluation(
            save_report=False,
            service_wrapper=_spy_wrapper,
            run_id="spy_check",
        )

        self.assertEqual(len(report["executions"]), 27)
        for ex in report["executions"]:
            self.assertEqual(ex["router_llm_calls"], 1)

        # Every single one of the 8 real production Services was genuinely invoked
        for cap, spy_list in spies.items():
            total_calls = sum(s.call_count for s in spy_list)
            self.assertGreaterEqual(
                total_calls,
                1,
                f"Real production service for {cap} was not called!",
            )
        self.assertEqual(sum(len(v) for v in spies.values()), 27)

    # ------------------------------------------------------------------
    # 3. Mechanistic Verification: AST Non-Duplication & Isolation Audit
    # ------------------------------------------------------------------

    def test_ground_truth_and_validators_never_duplicate_or_call_services(self):
        forbidden_prefixes = (
            "app.agents.inventory.services",
            "app.agents.inventory.repositories",
            "app.agents.inventory.tools",
            "app.agents.inventory.agent",
            "app.agents.inventory.graph",
            "app.data.db",
            "unittest",
        )

        for filename in (
            "business_accuracy_scenarios.py",
            "business_accuracy_validators.py",
        ):
            file_path = _EVAL_DIR / filename
            tree = ast.parse(file_path.read_text(encoding="utf-8"))
            imported_modules: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported_modules.append(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_modules.append(node.module)

            for mod in imported_modules:
                for forbidden in forbidden_prefixes:
                    self.assertFalse(
                        mod == forbidden or mod.startswith(f"{forbidden}."),
                        f"{filename} must not import {mod!r} (forbidden: {forbidden!r}).",
                    )

        # Runner must also never import unittest
        runner_tree = ast.parse(
            (_EVAL_DIR / "run_business_accuracy_evaluation.py").read_text(
                encoding="utf-8"
            )
        )
        for node in ast.walk(runner_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "unittest")
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith("unittest"))

    # ------------------------------------------------------------------
    # 4. Mechanistic Verification: Zero Production DB & Zero Credentials
    # ------------------------------------------------------------------

    def test_zero_production_db_access_and_no_credentials_required(self):
        def _boom(*args, **kwargs):
            raise AssertionError(
                "Production DB engine or production Repository must NEVER be accessed!"
            )

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("DATABASE_URL", "GROQ_API_KEY")
        }

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch("app.data.db.get_db_engine", side_effect=_boom),
            patch(
                "app.agents.inventory.repositories.inventory_repository.InventoryRepository.__init__",
                side_effect=_boom,
            ),
            patch(
                "app.agents.inventory.repositories.stockout_detection_repository.StockoutDetectionRepository.__init__",
                side_effect=_boom,
            ),
            patch(
                "app.agents.inventory.repositories.overstock_detection_repository.OverstockDetectionRepository.__init__",
                side_effect=_boom,
            ),
            patch(
                "app.agents.inventory.repositories.inventory_turnover_repository.InventoryTurnoverRepository.__init__",
                side_effect=_boom,
            ),
            patch(
                "app.agents.inventory.repositories.reorder_point_repository.ReorderPointRepository.__init__",
                side_effect=_boom,
            ),
            patch(
                "app.agents.inventory.repositories.inventory_risk_repository.InventoryRiskRepository.__init__",
                side_effect=_boom,
            ),
            patch(
                "app.agents.inventory.repositories.warehouse_capacity_repository.WarehouseCapacityRepository.__init__",
                side_effect=_boom,
            ),
            patch(
                "app.agents.inventory.repositories.replenishment_requirement_repository.ReplenishmentRequirementRepository.__init__",
                side_effect=_boom,
            ),
        ):
            report = run_business_accuracy_evaluation(
                save_report=False, run_id="zero_db_check"
            )
            self.assertEqual(report["metrics"]["scenario_level"]["total_executions"], 27)
            self.assertEqual(
                report["metrics"]["scenario_level"]["execution_failure_scenarios"],
                0,
            )

    # ------------------------------------------------------------------
    # 5. Repeatability & JSON Report Persistence
    # ------------------------------------------------------------------

    def test_repeatability_across_repeated_runs(self):
        r1 = run_business_accuracy_evaluation(
            save_report=False, run_id="repeat_001"
        )
        r2 = run_business_accuracy_evaluation(
            save_report=False, run_id="repeat_001"
        )
        r1_cmp = {k: v for k, v in r1.items() if k != "timestamp_utc"}
        r2_cmp = {k: v for k, v in r2.items() if k != "timestamp_utc"}
        self.assertEqual(r1_cmp, r2_cmp)

    def test_report_persistence_to_json_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "phase2_report.json"
            report = run_business_accuracy_evaluation(
                scenario_ids=["EXEC_01"],
                output_path=out_file,
                save_report=True,
                run_id="persist_check",
            )
            self.assertTrue(out_file.exists())
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["run_id"], report["run_id"])
            self.assertEqual(loaded["metrics"]["scenario_level"]["total_scenarios"], 1)

    # ------------------------------------------------------------------
    # 6. All 8 Mutation-Sensitivity Categories (Zero Production Changes)
    # ------------------------------------------------------------------

    def test_mutation_1_numeric_value_error_detected(self):
        def _mutate(execution, output: AgentOutput):
            mutated = output.model_copy(deep=True)
            mutated.data["stock_levels"][0]["available_quantity"] = 71
            return mutated

        report = run_business_accuracy_evaluation(
            scenario_ids=["EXEC_01"],
            save_report=False,
            output_mutator=_mutate,
        )
        ex = report["executions"][0]
        self.assertEqual(ex["outcome"], "business_fail")
        self.assertEqual(ex["dimensions"]["data_accuracy"]["status"], "failed")
        self.assertEqual(
            ex["value_mismatches"][0]["field_path"], "available_quantity"
        )
        self.assertEqual(ex["subcases"][0]["outcome"], "business_fail")

    def test_mutation_2_none_vs_zero_violation_detected(self):
        def _mutate(execution, output: AgentOutput):
            mutated = output.model_copy(deep=True)
            mutated.data["stockout_results"][0]["average_daily_demand"] = 0
            return mutated

        report = run_business_accuracy_evaluation(
            scenario_ids=["EXEC_04"],
            save_report=False,
            output_mutator=_mutate,
        )
        ex = report["executions"][0]
        self.assertEqual(ex["outcome"], "business_fail")
        self.assertEqual(
            ex["value_mismatches"][0]["field_path"], "average_daily_demand"
        )
        self.assertIsNone(ex["value_mismatches"][0]["expected_value"])
        self.assertEqual(ex["value_mismatches"][0]["actual_value"], 0)
        self.assertEqual(ex["subcases"][0]["outcome"], "business_fail")

    def test_mutation_3_boundary_status_error_detected(self):
        def _mutate(execution, output: AgentOutput):
            mutated = output.model_copy(deep=True)
            for row in mutated.data["warehouse_results"]:
                if row["warehouse_id"] == "WH_06":
                    row["status"] = "medium"
            return mutated

        report = run_business_accuracy_evaluation(
            scenario_ids=["EXEC_19"],
            save_report=False,
            output_mutator=_mutate,
        )
        ex = report["executions"][0]
        self.assertEqual(ex["outcome"], "business_fail")
        sc_map = {s["subcase_id"]: s for s in ex["subcases"]}
        self.assertEqual(sc_map["SC_CAP07_UTIL_85_00"]["outcome"], "business_fail")

    def test_mutation_4_schema_only_violation_segregated_from_exact_metrics(self):
        def _mutate(execution, output: AgentOutput):
            mutated = output.model_copy(deep=True)
            mutated.data["reorder_results"][0]["configured_reorder_level"] = "bad_str"
            mutated.data["reorder_results"][0]["rogue_extra_key"] = 123
            return mutated

        report = run_business_accuracy_evaluation(
            scenario_ids=["EXEC_13"],
            save_report=False,
            output_mutator=_mutate,
        )
        ex = report["executions"][0]
        self.assertEqual(ex["outcome"], "business_fail")
        self.assertEqual(len(ex["value_mismatches"]), 0)
        self.assertEqual(len(ex["schema_violations"]), 2)
        fb = report["metrics"]["field_level_capability_payload"]["option_b"]
        # Exact-value accuracy stays 100%, while schema-only compliance drops!
        self.assertEqual(fb["exact_value_accuracy_rate"], 100.0)
        self.assertLess(fb["schema_compliance_rate"], 100.0)

    def test_mutation_5_nested_risk_factor_and_warehouse_isolation_breach(self):
        def _mutate(execution, output: AgentOutput):
            mutated = output.model_copy(deep=True)
            p1 = mutated.data["risk_results"][0]
            p1["overall_risk_score"] = 10.0
            p1["risk_factors"]["warehouse_capacity"]["scope"] = "product_level"
            return mutated

        report = run_business_accuracy_evaluation(
            scenario_ids=["EXEC_16"],
            save_report=False,
            output_mutator=_mutate,
        )
        ex = report["executions"][0]
        self.assertEqual(ex["outcome"], "business_fail")
        self.assertEqual(
            ex["dimensions"]["risk_assessment_accuracy"]["status"], "failed"
        )
        paths = [vm["field_path"] for vm in ex["value_mismatches"]]
        self.assertIn("overall_risk_score", paths)
        self.assertIn("risk_factors.warehouse_capacity.scope", paths)

    def test_mutation_6_recommendation_semantic_violations_detected(self):
        # Cap 6: drop expected recommendation + corrupt priority of remaining
        def _mutate_cap6(execution, output: AgentOutput):
            mutated = output.model_copy(deep=True)
            mutated.recommendations = [
                Recommendation(
                    action=mutated.recommendations[0].action,
                    reason=mutated.recommendations[0].reason,
                    priority="low",
                )
            ]
            return mutated

        rep6 = run_business_accuracy_evaluation(
            scenario_ids=["EXEC_15A"],
            save_report=False,
            output_mutator=_mutate_cap6,
        )
        self.assertEqual(
            rep6["executions"][0]["dimensions"]["recommendation_validity"]["status"],
            "failed",
        )

        # Cap 1: unexpected recommendation must fail Dimension D (not not_evaluated)
        def _mutate_cap1(execution, output: AgentOutput):
            mutated = output.model_copy(deep=True)
            mutated.recommendations = [
                Recommendation(
                    action="Unexpected action",
                    reason="Not allowed for Cap 1",
                    priority="low",
                )
            ]
            return mutated

        rep1 = run_business_accuracy_evaluation(
            scenario_ids=["EXEC_01"],
            save_report=False,
            output_mutator=_mutate_cap1,
        )
        self.assertEqual(
            rep1["executions"][0]["dimensions"]["recommendation_validity"]["status"],
            "failed",
        )

    def test_mutation_7_outer_contract_violation_isolated_from_payload_leaf_totals(self):
        def _mutate(execution, output: AgentOutput):
            mutated = output.model_copy(deep=True)
            mutated.agent_name = "wrong_agent"
            mutated.summary = "Leaked key gsk-secret123456"
            return mutated

        report = run_business_accuracy_evaluation(
            scenario_ids=["EXEC_01"],
            save_report=False,
            output_mutator=_mutate,
        )
        oc = report["metrics"]["outer_agent_output_contract_validity"]
        fa = report["metrics"]["field_level_capability_payload"]["option_a"]
        self.assertEqual(oc["failed"], 1)
        self.assertEqual(oc["rate_pct"], 0.0)
        # Capability payload leaf count remains strictly 18 (3 x 6), unaffected by outer fields
        self.assertEqual(fa["total_expected_leaf_fields"], 18)
        self.assertEqual(fa["exact_value_accuracy_rate"], 100.0)
        self.assertEqual(report["executions"][0]["outcome"], "business_fail")

    def test_mutation_8_execution_failure_rollup_and_not_evaluated_propagation(self):
        def _mutate(execution, output: AgentOutput):
            if execution.execution_id == "EXEC_14A":
                return AgentOutput(
                    request_id=output.request_id,
                    task_id=output.task_id,
                    agent_name="inventory_agent",
                    status="failed",
                    summary="Simulated execution failure.",
                    errors=[
                        AgentError(
                            code="TOOL_EXECUTION_ERROR",
                            message="Simulated failure.",
                        )
                    ],
                )
            return output

        report = run_business_accuracy_evaluation(
            scenario_ids=["BA_CAP05_MISSING_DATA_AND_LEADTIME_FALLBACK"],
            save_report=False,
            output_mutator=_mutate,
        )
        parent = report["parent_scenarios"][0]
        self.assertEqual(parent["outcome"], "execution_failure")
        for dim in parent["dimensions"].values():
            self.assertEqual(dim["status"], "not_evaluated")
            self.assertEqual(dim["reason"], "execution_failure")

        self.assertEqual(
            report["metrics"]["scenario_level"]["business_evaluation_pass_rate"],
            None,
        )
        self.assertEqual(
            report["metrics"]["execution_failure"]["execution_failure_rate"],
            100.0,
        )
        self.assertEqual(
            report["metrics"]["execution_failure"]["execution_failure_subcases"],
            7,
        )

    def test_unclassified_expected_field_raises_configuration_error(self):
        with self.assertRaises(ValueError):
            validate_record_schema_and_values(
                scenario_id="S_TEST",
                execution_id="E_TEST",
                capability="stock_level_monitoring",
                actual_record={"product_id": "P1", "warehouse_id": "WH1"},
                expected_record={
                    "product_id": "P1",
                    "warehouse_id": "WH1",
                    "snapshot_date": "2026-03-15",
                    "on_hand_quantity": 10,
                    "reserved_quantity": 0,
                    "available_quantity": 10,
                    "unknown_unclassified_field": 999,
                },
            )


if __name__ == "__main__":
    unittest.main()
