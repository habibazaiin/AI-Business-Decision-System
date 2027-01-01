from tests.optimization.eval_optimization import (
    format_markdown_report,
    run_optimization_eval,
)


def test_optimization_eval_harness_passes_all_suites():
    report = run_optimization_eval()
    assert report["total_cases"] == 24
    assert report["overall_accuracy"] == 1.0, f"Failures: {report['failures']}"
    assert report["status_detection"]["accuracy"] == 1.0
    assert report["constraint_satisfaction"]["accuracy"] == 1.0
    assert report["scenario_differentiation"]["accuracy"] == 1.0
    assert report["agent_extraction"]["accuracy"] == 1.0
    assert report["escalation_alignment"]["accuracy"] == 1.0

    md = format_markdown_report(report)
    assert "Google OR-Tools (GLOP)" in md
    assert "Hard Constraint Satisfaction" in md
    assert "100.0%" in md
