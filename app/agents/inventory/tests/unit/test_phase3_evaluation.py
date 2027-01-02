"""
Unit and mutation tests for Phase 3 Evaluation:
- Part 1: Classification Metrics (Precision, Recall, F1, FPR, FNR)
- Part 2: Robustness to Input Variations & Consistency Across Repeated Runs

All tests run 100% offline with zero Groq API calls and zero PostgreSQL access.
"""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

from langchain_core.messages import AIMessage

from app.agents.inventory.evaluation.classification_metrics import (
    BINARY_DETECTORS,
    compute_confusion_metrics,
    format_classification_metrics_summary,
    run_classification_metrics_evaluation,
)
from app.agents.inventory.evaluation.robustness_evaluation import (
    CONSISTENCY_SCENARIOS,
    ROBUSTNESS_SCENARIOS,
    format_robustness_summary,
    run_robustness_and_consistency_evaluation,
)
from app.contracts.agent_output import AgentOutput


_EVAL_DIR = Path(__file__).resolve().parents[2] / "evaluation"


class TestPhase3ClassificationMetrics(unittest.TestCase):
    """Tests for Precision, Recall, F1, FPR, and FNR confusion matrices."""

    def test_all_9_detectors_achieve_perfect_precision_recall_zero_fp_fn(self):
        report = run_classification_metrics_evaluation(
            save_report=False, run_id="p3_cm_clean"
        )
        ov = report["overall_micro"]
        self.assertEqual(ov["detectors_count"], len(BINARY_DETECTORS))
        self.assertEqual(ov["detectors_count"], 9)
        self.assertGreater(ov["tp"], 0)
        self.assertGreater(ov["tn"], 0)
        self.assertEqual(ov["fp"], 0)
        self.assertEqual(ov["fn"], 0)
        self.assertEqual(ov["precision_pct"], 100.0)
        self.assertEqual(ov["recall_pct"], 100.0)
        self.assertEqual(ov["f1_score_pct"], 100.0)
        self.assertEqual(ov["false_positive_rate_pct"], 0.0)
        self.assertEqual(ov["false_negative_rate_pct"], 0.0)

        for det_id, det in report["detectors"].items():
            self.assertEqual(det["fp"], 0, f"{det_id} had unexpected FP")
            self.assertEqual(det["fn"], 0, f"{det_id} had unexpected FN")
            self.assertEqual(det["precision_pct"], 100.0, det_id)
            self.assertEqual(det["recall_pct"], 100.0, det_id)
            self.assertEqual(det["false_positive_rate_pct"], 0.0, det_id)
            self.assertEqual(det["false_negative_rate_pct"], 0.0, det_id)

        summary = format_classification_metrics_summary(report)
        self.assertIn("Precision=100.0%", summary)
        self.assertIn("FPR=0.0%", summary)

    def test_false_positive_mutation_increases_fp_and_fpr(self):
        def _inject_fp(execution, output: AgentOutput) -> AgentOutput:
            mutated = output.model_copy(deep=True)
            # Healthy stockout record -> falsely flagged at_risk (FP)
            if execution.execution_id == "EXEC_03":
                for r in mutated.data["stockout_results"]:
                    if r["product_id"] == "P3":
                        r["status"] = "at_risk"
            # insufficient_data overstock record -> falsely flagged overstock (FP)
            if execution.execution_id == "EXEC_07":
                for r in mutated.data["overstock_results"]:
                    if r["product_id"] == "P3":
                        r["status"] = "overstock"
            return mutated

        report = run_classification_metrics_evaluation(
            save_report=False, output_mutator=_inject_fp, run_id="p3_fp"
        )
        sd = report["detectors"]["stockout_detection"]
        od = report["detectors"]["overstock_detection"]

        self.assertEqual(sd["fp"], 1)
        self.assertLess(sd["precision_pct"], 100.0)
        self.assertGreater(sd["false_positive_rate_pct"], 0.0)

        self.assertEqual(od["fp"], 1)
        self.assertLess(od["precision_pct"], 100.0)

    def test_false_negative_mutation_increases_fn_and_fnr(self):
        def _inject_fn(execution, output: AgentOutput) -> AgentOutput:
            mutated = output.model_copy(deep=True)
            # Critical risk -> downgraded to high (FN for critical_risk_detection)
            if execution.execution_id == "EXEC_15A":
                mutated.data["risk_results"][0]["status"] = "high"
            # replenishment_required True -> withheld None (FN)
            if execution.execution_id == "EXEC_22":
                mutated.data["replenishment_results"][0]["replenishment_required"] = None
            return mutated

        report = run_classification_metrics_evaluation(
            save_report=False, output_mutator=_inject_fn, run_id="p3_fn"
        )
        cr = report["detectors"]["critical_risk_detection"]
        rr = report["detectors"]["replenishment_required_detection"]

        self.assertEqual(cr["fn"], 1)
        self.assertLess(cr["recall_pct"], 100.0)
        self.assertGreater(cr["false_negative_rate_pct"], 0.0)

        self.assertEqual(rr["fn"], 1)
        self.assertLess(rr["recall_pct"], 100.0)

    def test_compute_confusion_metrics_zero_denominator_safe(self):
        zero_all = compute_confusion_metrics(0, 0, 0, 0)
        self.assertIsNone(zero_all["precision_pct"])
        self.assertIsNone(zero_all["recall_pct"])
        self.assertIsNone(zero_all["f1_score_pct"])
        self.assertIsNone(zero_all["false_positive_rate_pct"])
        self.assertIsNone(zero_all["false_negative_rate_pct"])


class TestPhase3RobustnessAndConsistency(unittest.TestCase):
    """Tests for Input Variation Robustness and Repeated-Run Consistency."""

    def test_offline_robustness_and_consistency_suite_passes(self):
        report = run_robustness_and_consistency_evaluation(
            mode="offline",
            repeats=3,
            save_report=False,
            run_id="p3_rob_off",
        )
        self.assertEqual(report["mode"], "offline")
        self.assertEqual(report["routing_source"], "offline_simulated_router")

        rm = report["robustness_metrics"]
        self.assertEqual(rm["total_scenarios"], len(ROBUSTNESS_SCENARIOS))
        self.assertEqual(rm["total_scenarios"], 10)
        self.assertEqual(rm["passed_scenarios"], 10)
        self.assertEqual(rm["failed_scenarios"], 0)
        self.assertEqual(rm["tool_selection"]["rate_pct"], 100.0)
        self.assertEqual(rm["parameter_extraction"]["evaluated"], 5)
        self.assertEqual(rm["parameter_extraction"]["rate_pct"], 100.0)
        self.assertEqual(rm["guardrail_check"]["evaluated"], 1)
        self.assertEqual(rm["guardrail_check"]["rate_pct"], 100.0)

        # Verify pre-LLM Arabic guardrail executed zero graph invocations
        guard_row = next(
            r
            for r in report["robustness_scenarios"]
            if r["scenario_id"] == "VAR_10_UNSUPPORTED_ARABIC_GUARDRAIL"
        )
        self.assertEqual(guard_row["graph_invocations"], 0)
        self.assertIn("UNSUPPORTED_CAPABILITY", guard_row["error_codes"])

        cm = report["consistency_metrics"]
        self.assertEqual(cm["scenarios_tested"], len(CONSISTENCY_SCENARIOS))
        self.assertEqual(cm["total_repeated_runs"], 9)
        self.assertEqual(cm["tool_agreement_rate_pct"], 100.0)
        self.assertEqual(cm["args_agreement_rate_pct"], 100.0)
        self.assertEqual(cm["status_agreement_rate_pct"], 100.0)
        self.assertEqual(cm["full_output_agreement_rate_pct"], 100.0)

        summary = format_robustness_summary(report)
        self.assertIn("OFFLINE MODE", summary)
        self.assertIn("full_output_agree=100.0%", summary)

    def test_live_mode_detects_param_error_and_repeat_drift_with_pacing(self):
        """Simulate a slightly inconsistent live LLM to verify detection & pacing."""
        sleep_calls: list[float] = []

        class _DriftingFakeLiveLLM:
            def __init__(self):
                self.calls = 0

            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                self.calls += 1
                text = str(messages[-1].content)
                # Map task_type in prompt to tool
                if '"task_type": "stock_level_monitoring"' in text:
                    name, args = "stock_level_monitoring_tool", {}
                elif '"task_type": "stockout_detection"' in text:
                    # Deliberately drift on CONS_01 repeat #2 (30 instead of 45)
                    if "CONS_01_STOCKOUT_45D_R2" in text:
                        name, args = "stockout_detection_tool", {"analysis_period_days": 30}
                    # Deliberately miss param on VAR_02 (30 instead of 45)
                    elif "VAR_02_EGYPTIAN_ARABIC_STOCKOUT_PARAM" in text:
                        name, args = "stockout_detection_tool", {"analysis_period_days": 30}
                    else:
                        name, args = "stockout_detection_tool", {"analysis_period_days": 45}
                elif '"task_type": "overstock_detection"' in text:
                    name, args = "overstock_detection_tool", {
                        "analysis_period_days": 60,
                        "max_days_of_supply": 90,
                    }
                elif '"task_type": "inventory_turnover_analysis"' in text:
                    name, args = "inventory_turnover_analysis_tool", {}
                elif '"task_type": "reorder_point_monitoring"' in text:
                    name, args = "reorder_point_monitoring_tool", {
                        "default_lead_time_days": 7.0
                    }
                elif '"task_type": "inventory_risk_assessment"' in text:
                    if "VAR_06_ARABIC_RISK_CONFIDENCE_PARAM" in text:
                        name, args = "inventory_risk_assessment_tool", {
                            "minimum_confidence": 0.6
                        }
                    else:
                        name, args = "inventory_risk_assessment_tool", {}
                elif '"task_type": "warehouse_capacity_analysis"' in text:
                    name, args = "warehouse_capacity_analysis_tool", {}
                else:
                    if "VAR_09_MULTI_PARAM_REPLENISH" in text:
                        name, args = "replenishment_requirement_analysis_tool", {
                            "analysis_period_days": 45,
                            "default_lead_time_days": 5.0,
                        }
                    elif "CONS_03_REPLENISHMENT_7D" in text:
                        name, args = "replenishment_requirement_analysis_tool", {
                            "default_lead_time_days": 7.0
                        }
                    else:
                        name, args = "replenishment_requirement_analysis_tool", {}

                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": name,
                            "args": args,
                            "id": f"sim_{self.calls}",
                            "type": "tool_call",
                        }
                    ],
                    usage_metadata={
                        "input_tokens": 100,
                        "output_tokens": 20,
                        "total_tokens": 120,
                    },
                )

        report = run_robustness_and_consistency_evaluation(
            mode="live",
            repeats=2,
            batch_size=3,
            cooldown_seconds=10.0,
            save_report=False,
            live_llm_factory=_DriftingFakeLiveLLM,
            sleep_fn=sleep_calls.append,
            run_id="p3_drift_check",
        )
        # 9 robustness calls + 6 consistency calls = 15 calls -> 4 cooldown pauses (after 3,6,9,12)
        self.assertEqual(len(sleep_calls), 4)
        self.assertEqual(report["token_usage"]["total_tokens"], 15 * 120)

        # Tool selection still 100%, but parameter extraction caught VAR_02 error (4/5 = 80%)
        rm = report["robustness_metrics"]
        self.assertEqual(rm["tool_selection"]["rate_pct"], 100.0)
        self.assertEqual(rm["parameter_extraction"]["passed"], 4)
        self.assertEqual(rm["parameter_extraction"]["failed"], 1)

        # Consistency caught CONS_01 args drift (2/3 = 66.67%)
        cm = report["consistency_metrics"]
        self.assertEqual(cm["tool_agreement_rate_pct"], 100.0)
        self.assertEqual(cm["args_agreement_rate_pct"], 66.67)

    def test_phase3_modules_never_import_unittest(self):
        for filename in (
            "classification_metrics.py",
            "robustness_evaluation.py",
        ):
            tree = ast.parse(
                (_EVAL_DIR / filename).read_text(encoding="utf-8")
            )
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "unittest")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith("unittest"))


if __name__ == "__main__":
    unittest.main()
