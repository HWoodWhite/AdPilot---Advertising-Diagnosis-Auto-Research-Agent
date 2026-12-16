"""Pytest verification over the 36-case Golden Set evaluation suite."""

from __future__ import annotations

from eval.run_eval import run_evaluation


def test_golden_set_deterministic_evaluation_passes() -> None:
    summary = run_evaluation(mode="deterministic")
    m = summary["metrics"]
    assert summary["total_cases"] >= 42
    assert m["metric_calculation_accuracy"] == 1.0
    assert m["structured_output_validity"] == 1.0
    assert m["tool_call_success_rate"] == 1.0
    assert m["anomaly_detection_precision"] >= 0.90
    assert m["anomaly_detection_recall"] >= 0.90
    assert m["out_of_kb_abstention_accuracy"] == 1.0
    assert m["literature_citation_rate"] == 1.0
    assert m["multi_agent_collab_rate"] == 1.0
    assert m["critic_approval_rate"] == 1.0
    assert m["task_completion_rate"] >= 0.95
