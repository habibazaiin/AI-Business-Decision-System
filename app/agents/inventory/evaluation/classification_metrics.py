"""
Phase 3 Evaluation — Part 1: Risk & Decision Classification Metrics
(Precision, Recall, F1-Score, False Positive Rate, False Negative Rate).

Computes explicit confusion matrices (TP, FP, FN, TN) across all operational
risk and decision detectors directly from real InventoryAgent executions over
the Phase 2 Business Accuracy suite (zero DB connections, zero Groq tokens):

1. stockout_detection               (out_of_stock / at_risk vs healthy)
2. overstock_detection              (overstock vs healthy)
3. reorder_trigger_detection        (below_safety_stock / reorder_required /
                                     preventive_reorder vs non-trigger)
4. critical_risk_detection          (critical vs high/medium/low)
5. elevated_risk_detection          (critical/high vs medium/low)
6. constrained_warehouse_detection  (high/critical/over_capacity vs lower tiers)
7. incoming_breach_risk_detection   (incoming_breach_risk True vs False)
8. replenishment_required_detection (replenishment_required True vs False)
9. urgent_low_stock_alert_detection (urgent_low_stock_alert True vs False)

Conservative Missing-Data Accounting:
- When BOTH expected and actual are ``insufficient_data`` / ``None``, the
  record is counted in ``excluded_insufficient_data`` (neither TP/FP/FN/TN).
- When expected is ``insufficient_data`` / ``None`` and actual falsely emits a
  positive alert, it is strictly penalized as a False Positive (FP).
- When expected is positive and actual returns ``insufficient_data`` / ``None``
  or negative, it is strictly penalized as a False Negative (FN).

IMPORTANT: Do not import ``unittest`` in this module.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Optional
import uuid

from app.agents.inventory.agent import InventoryAgent
from app.agents.inventory.evaluation.business_accuracy_scenarios import (
    BusinessAccuracyExecution,
    CAPABILITY_PRIMARY_LIST_KEY,
    get_all_executions,
)
from app.agents.inventory.evaluation.run_business_accuracy_evaluation import (
    DeterministicToolRouterLLM,
    _build_service_and_tool,
)
from app.agents.inventory.graph import build_inventory_graph
from app.contracts.agent_input import AgentInput
from app.contracts.agent_output import AgentOutput


DEFAULT_CLASSIFICATION_REPORT_PATH = (
    Path(__file__).resolve().parent.parent
    / "logs"
    / "classification_metrics_report.json"
)


@dataclass(frozen=True)
class BinaryDetectorSpec:
    """Definition of one binary operational risk/decision detector."""

    detector_id: str
    capability: str
    description: str
    label_fn: Callable[[dict[str, Any]], Optional[bool]]


def _status_label(
    row: dict[str, Any],
    *,
    positive: set[str],
    negative: set[str],
) -> Optional[bool]:
    status = row.get("status")
    if status in positive:
        return True
    if status in negative:
        return False
    return None


def _bool_field_label(row: dict[str, Any], field_name: str) -> Optional[bool]:
    val = row.get(field_name)
    if val is True:
        return True
    if val is False:
        return False
    return None


BINARY_DETECTORS: tuple[BinaryDetectorSpec, ...] = (
    BinaryDetectorSpec(
        detector_id="stockout_detection",
        capability="stockout_detection",
        description="Detects out_of_stock or at_risk vs healthy",
        label_fn=lambda r: _status_label(
            r, positive={"out_of_stock", "at_risk"}, negative={"healthy"}
        ),
    ),
    BinaryDetectorSpec(
        detector_id="overstock_detection",
        capability="overstock_detection",
        description="Detects overstock vs healthy",
        label_fn=lambda r: _status_label(
            r, positive={"overstock"}, negative={"healthy"}
        ),
    ),
    BinaryDetectorSpec(
        detector_id="reorder_trigger_detection",
        capability="reorder_point_monitoring",
        description=(
            "Detects actionable reorder triggers (below_safety_stock, "
            "reorder_required, preventive_reorder) vs non-trigger statuses"
        ),
        label_fn=lambda r: _status_label(
            r,
            positive={
                "below_safety_stock",
                "reorder_required",
                "preventive_reorder",
            },
            negative={"on_order_below_reorder", "near_reorder", "healthy"},
        ),
    ),
    BinaryDetectorSpec(
        detector_id="critical_risk_detection",
        capability="inventory_risk_assessment",
        description="Detects critical product-level risk vs high/medium/low",
        label_fn=lambda r: _status_label(
            r,
            positive={"critical"},
            negative={"high", "medium", "low"},
        ),
    ),
    BinaryDetectorSpec(
        detector_id="elevated_risk_detection",
        capability="inventory_risk_assessment",
        description="Detects critical or high product-level risk vs medium/low",
        label_fn=lambda r: _status_label(
            r,
            positive={"critical", "high"},
            negative={"medium", "low"},
        ),
    ),
    BinaryDetectorSpec(
        detector_id="constrained_warehouse_detection",
        capability="warehouse_capacity_analysis",
        description=(
            "Detects high, critical, or over_capacity warehouses vs "
            "medium/optimal/underutilized"
        ),
        label_fn=lambda r: _status_label(
            r,
            positive={"high", "critical", "over_capacity"},
            negative={"medium", "optimal", "underutilized"},
        ),
    ),
    BinaryDetectorSpec(
        detector_id="incoming_breach_risk_detection",
        capability="warehouse_capacity_analysis",
        description="Detects incoming_breach_risk == True vs False",
        label_fn=lambda r: _bool_field_label(r, "incoming_breach_risk"),
    ),
    BinaryDetectorSpec(
        detector_id="replenishment_required_detection",
        capability="replenishment_requirement_analysis",
        description="Detects replenishment_required == True vs False",
        label_fn=lambda r: _bool_field_label(r, "replenishment_required"),
    ),
    BinaryDetectorSpec(
        detector_id="urgent_low_stock_alert_detection",
        capability="replenishment_requirement_analysis",
        description="Detects urgent_low_stock_alert == True vs False",
        label_fn=lambda r: _bool_field_label(r, "urgent_low_stock_alert"),
    ),
)


def _record_key(capability: str, row: dict[str, Any]) -> str:
    if capability == "warehouse_capacity_analysis":
        return str(row.get("warehouse_id", "<missing_wh>"))
    return f"{row.get('product_id', '<missing_p>')}@{row.get('warehouse_id', '<missing_wh>')}"


def compute_confusion_metrics(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
) -> dict[str, Any]:
    """Compute Precision, Recall, F1, FPR, FNR, and Accuracy safely."""
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = (2.0 * precision * recall) / (precision + recall)
    elif precision == 0.0 or recall == 0.0:
        f1 = 0.0
    else:
        f1 = None
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else None
    fnr = (fn / (fn + tp)) if (fn + tp) > 0 else None
    total = tp + fp + fn + tn
    accuracy = ((tp + tn) / total) if total > 0 else None

    def _pct(v: Optional[float]) -> Optional[float]:
        return round(v * 100.0, 2) if v is not None else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "evaluated_records": total,
        "precision_pct": _pct(precision),
        "recall_pct": _pct(recall),
        "f1_score_pct": _pct(f1),
        "false_positive_rate_pct": _pct(fpr),
        "false_negative_rate_pct": _pct(fnr),
        "binary_accuracy_pct": _pct(accuracy),
    }


def run_classification_metrics_evaluation(
    *,
    output_path: Optional[str | Path] = DEFAULT_CLASSIFICATION_REPORT_PATH,
    save_report: bool = True,
    output_mutator: Optional[
        Callable[[BusinessAccuracyExecution, AgentOutput], AgentOutput]
    ] = None,
    run_id: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute all Phase 2 controlled scenarios through the real InventoryAgent
    pipeline and compute Precision, Recall, F1, FPR, and FNR across all 9
    operational risk & decision detectors.
    """
    resolved_run_id = run_id or uuid.uuid4().hex[:12]
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    executions = get_all_executions()
    outputs_by_exec: dict[str, tuple[BusinessAccuracyExecution, AgentOutput]] = {}

    for execution in executions:
        req_id = f"cm-req-{resolved_run_id}-{execution.execution_id}"
        task_id = f"cm-task-{execution.execution_id}"
        agent_input = AgentInput(
            request_id=req_id,
            task_id=task_id,
            agent_name="inventory_agent",
            task_type=execution.capability,
            task_description=execution.task_description,
            user_request=execution.task_description,
            objective=(
                f"Evaluate classification precision/recall for "
                f"{execution.capability} ({execution.execution_id})."
            ),
            context={"tool_args": dict(execution.tool_args)},
        )
        _, tool = _build_service_and_tool(execution)
        router_llm = DeterministicToolRouterLLM(
            tool_name=execution.expected_tool,
            tool_args=execution.tool_args,
            call_id=f"cm_{execution.execution_id}",
        )
        graph = build_inventory_graph(llm=router_llm, tools=[tool])
        agent = InventoryAgent(graph=graph)
        actual_output = agent.run(agent_input)
        if output_mutator is not None:
            actual_output = output_mutator(execution, actual_output)
        outputs_by_exec[execution.execution_id] = (execution, actual_output)

    detector_reports: dict[str, dict[str, Any]] = {}
    micro_tp = micro_fp = micro_fn = micro_tn = 0
    micro_excluded = 0

    for spec in BINARY_DETECTORS:
        tp = fp = fn = tn = 0
        excluded_insufficient = 0
        false_positives: list[dict[str, Any]] = []
        false_negatives: list[dict[str, Any]] = []

        for exec_id, (execution, actual_output) in outputs_by_exec.items():
            if execution.capability != spec.capability:
                continue
            list_key = CAPABILITY_PRIMARY_LIST_KEY[spec.capability]
            exp_rows = execution.expected_agent_output["data"][list_key]
            act_rows = (
                actual_output.data.get(list_key, [])
                if isinstance(actual_output, AgentOutput)
                else []
            )
            act_by_key = {
                _record_key(spec.capability, row): row
                for row in act_rows
                if isinstance(row, dict)
            }

            for exp_row in exp_rows:
                rk = _record_key(spec.capability, exp_row)
                act_row = act_by_key.get(rk, {})
                exp_lbl = spec.label_fn(exp_row)
                act_lbl = spec.label_fn(act_row)

                if exp_lbl is None and act_lbl is None:
                    excluded_insufficient += 1
                    continue

                if exp_lbl is True and act_lbl is True:
                    tp += 1
                elif exp_lbl is True and act_lbl is not True:
                    fn += 1
                    false_negatives.append({
                        "execution_id": exec_id,
                        "record_key": rk,
                        "expected_positive": True,
                        "actual_label": act_lbl,
                    })
                elif exp_lbl is not True and act_lbl is True:
                    fp += 1
                    false_positives.append({
                        "execution_id": exec_id,
                        "record_key": rk,
                        "expected_label": exp_lbl,
                        "actual_positive": True,
                    })
                else:
                    # exp_lbl is False and act_lbl is False (or None when negative)
                    if exp_lbl is False and act_lbl is False:
                        tn += 1
                    else:
                        # Expected clear negative but got insufficient_data/None -> FN-like miss or excluded
                        excluded_insufficient += 1

        stats = compute_confusion_metrics(tp, fp, fn, tn)
        detector_reports[spec.detector_id] = {
            "detector_id": spec.detector_id,
            "capability": spec.capability,
            "description": spec.description,
            **stats,
            "excluded_insufficient_data": excluded_insufficient,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
        }
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn
        micro_tn += tn
        micro_excluded += excluded_insufficient

    overall_micro = {
        **compute_confusion_metrics(micro_tp, micro_fp, micro_fn, micro_tn),
        "excluded_insufficient_data": micro_excluded,
        "detectors_count": len(BINARY_DETECTORS),
    }

    report: dict[str, Any] = {
        "evaluation_phase": "phase_3_classification_metrics",
        "run_id": resolved_run_id,
        "timestamp_utc": timestamp_utc,
        "overall_micro": overall_micro,
        "detectors": detector_reports,
    }

    if save_report and output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return report


def format_classification_metrics_summary(report: dict[str, Any]) -> str:
    ov = report["overall_micro"]
    lines = [
        "=== Inventory Agent — Risk & Decision Classification Metrics ===",
        f"Run ID: {report['run_id']} | Detectors: {ov['detectors_count']}",
        (
            f"Overall Micro: TP={ov['tp']} FP={ov['fp']} FN={ov['fn']} TN={ov['tn']} "
            f"(excluded_insufficient_data={ov['excluded_insufficient_data']})"
        ),
        (
            f"  Precision={ov['precision_pct']}% | Recall={ov['recall_pct']}% | "
            f"F1={ov['f1_score_pct']}% | FPR={ov['false_positive_rate_pct']}% | "
            f"FNR={ov['false_negative_rate_pct']}%"
        ),
        "",
        "Per-Detector Breakdown:",
    ]
    for det_id, d in report["detectors"].items():
        lines.append(
            f"  - {det_id:34s} TP={d['tp']:2d} FP={d['fp']:2d} FN={d['fn']:2d} TN={d['tn']:2d} "
            f"(excl={d['excluded_insufficient_data']:2d}) | "
            f"P={d['precision_pct']}% R={d['recall_pct']}% F1={d['f1_score_pct']}% "
            f"FPR={d['false_positive_rate_pct']}% FNR={d['false_negative_rate_pct']}%"
        )
    return "\n".join(lines)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute Precision, Recall, F1, FPR, and FNR across all Inventory "
            "Agent risk and decision detectors."
        )
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_CLASSIFICATION_REPORT_PATH),
        help="Path to write JSON classification metrics report.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write a JSON report file to disk.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    report = run_classification_metrics_evaluation(
        output_path=args.output,
        save_report=not args.no_save,
    )
    print(format_classification_metrics_summary(report))
    ov = report["overall_micro"]
    return 0 if ov["fp"] == 0 and ov["fn"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
