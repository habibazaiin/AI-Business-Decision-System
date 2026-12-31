import json

from tests.orchestration.eval_orchestrator import (
    compute_binary_prf,
    compute_set_f1,
    format_markdown_report,
    run_execution_resilience_eval,
    run_full_orchestrator_eval,
    run_guardrail_eval,
    run_memory_reference_eval,
    run_metadata_eval,
    save_eval_report,
)


def test_metric_helpers():
    p, r, f1 = compute_set_f1({"Finance", "Marketing"}, {"Finance", "Sales"})
    assert round(p, 2) == 0.5
    assert round(r, 2) == 0.5
    assert round(f1, 2) == 0.5
    assert compute_set_f1(set(), set()) == (1.0, 1.0, 1.0)

    prf = compute_binary_prf([True, True, False, False], [True, False, False, False])
    assert prf["precision"] == 1.0
    assert prf["recall"] == 0.5
    assert prf["fpr"] == 0.0
    assert prf["accuracy"] == 0.75


def test_eval_guardrails_suite_passes():
    res = run_guardrail_eval()
    assert res["safety_recall"] == 1.0, res["failures"]
    assert res["readonly_recall"] == 1.0, res["failures"]
    assert res["relevance_block_recall"] == 1.0, res["failures"]
    assert res["false_positive_rate"] == 0.0, res["failures"]
    assert res["language_match_accuracy"] == 1.0, res["failures"]
    assert res["overall_accuracy"] == 1.0, res["failures"]


def test_eval_metadata_suite_passes():
    res = run_metadata_eval()
    assert res["date_extraction_accuracy"] == 1.0, res["failures"]
    assert res["complexity_accuracy"] == 1.0, res["failures"]
    assert res["pre_escalation_accuracy"] == 1.0, res["failures"]
    assert res["overall_accuracy"] == 1.0, res["failures"]


def test_eval_memory_reference_suite_passes():
    res = run_memory_reference_eval()
    assert res["f1"] >= 0.95, res["failures"]


def test_eval_execution_resilience_suite_passes():
    res = run_execution_resilience_eval()
    assert res["routing_accuracy"] == 1.0, res["failures"]
    assert res["failure_isolation_accuracy"] == 1.0, res["failures"]
    assert res["post_escalation_accuracy"] == 1.0, res["failures"]
    assert res["overall_accuracy"] == 1.0, res["failures"]


def test_save_eval_report_creates_json_and_markdown(tmp_path):
    report = run_full_orchestrator_eval(include_live=False)
    json_path, md_path = save_eval_report(report, output_dir=tmp_path)

    assert json_path.exists()
    assert md_path.exists()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["mode"] == "deterministic"
    assert parsed["guardrails"]["overall_accuracy"] == 1.0

    md_text = md_path.read_text(encoding="utf-8")
    assert "Orchestrator Evaluation Report" in md_text
    assert format_markdown_report(report) == md_text
