"""Real Golden Set evaluation runner generating eval/eval_results.json and docs/evaluation_report.md."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any
import numpy as np

from adpilot.agent.graph import AdPilotAgent
from adpilot.analytics.engine import safe_divide
from adpilot.config import PROJECT_ROOT, get_settings
from adpilot.data.store import AdDataStore
from adpilot.rag.retriever import AdKnowledgeRetriever
from adpilot.schemas.report import DiagnosisReport


def _check_metric_accuracy(store: AdDataStore, case: dict, report: DiagnosisReport) -> bool:
    if report.metric_summary is None:
        return False
    df = store.query_filtered(
        campaign_id=case.get("expected_campaign_id"),
        device=case.get("expected_device"),
        date_start=case.get("expected_date_start"),
        date_end=case.get("expected_date_end"),
    )
    imp = int(df["impressions"].sum())
    clk = int(df["clicks"].sum())
    conv = int(df["conversions"].sum())
    spend = float(df["spend"].sum())
    rev = float(df["revenue"].sum())

    expected_vals = {
        "impressions": imp,
        "clicks": clk,
        "conversions": conv,
        "spend": spend,
        "revenue": rev,
        "ctr": safe_divide(clk, imp),
        "cvr": safe_divide(conv, clk),
        "cpc": safe_divide(spend, clk),
        "cpm": safe_divide(spend * 1000.0, imp),
        "cpa": safe_divide(spend, conv),
        "roas": safe_divide(rev, spend),
    }

    ms = report.metric_summary
    for k, exp in expected_vals.items():
        got = getattr(ms, k)
        if exp is None:
            if got is not None:
                return False
        else:
            if got is None or not math.isclose(float(got), float(exp), rel_tol=1e-4, abs_tol=1e-4):
                return False
    return True


def run_evaluation(mode: str = "deterministic") -> dict[str, Any]:
    cfg = get_settings()
    golden_path = PROJECT_ROOT / "eval" / "golden_set.json"
    cases: list[dict] = json.loads(golden_path.read_text(encoding="utf-8"))

    stores = {
        "default": AdDataStore.from_csv_path(cfg.default_data_path, is_synthetic=True),
        "edge_cases": AdDataStore.from_csv_path(cfg.edge_data_path, is_synthetic=True),
    }
    retriever = AdKnowledgeRetriever(settings=cfg)
    agents = {
        k: AdPilotAgent(store=v, retriever=retriever, settings=cfg)
        for k, v in stores.items()
    }

    metric_checks = 0
    metric_passes = 0
    tp = fp = fn = 0
    tool_calls_total = 0
    tool_calls_ok = 0
    valid_outputs = 0
    evidence_checks = 0
    evidence_passes = 0
    abstention_total = 0
    abstention_passes = 0
    lit_checks = 0
    lit_passes = 0
    multi_agent_checks = 0
    multi_agent_passes = 0
    critic_approved_count = 0
    tasks_completed = 0
    latencies: list[float] = []

    category_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
    case_results: list[dict] = []

    for case in cases:
        ds_key = "default" if case["dataset"] == "none" else case["dataset"]
        agent = agents[ds_key]
        store = stores[ds_key]

        rep = agent.run(query=case["query"], mode=mode)  # type: ignore[arg-type]
        latencies.append(rep.latency_ms)

        # 1. Structured output validity + strict epistemic root cause guard
        is_valid = True
        try:
            DiagnosisReport.model_validate(rep.model_dump())
            if not rep.validation_passed or rep.verified_root_cause is not None:
                is_valid = False
        except Exception:
            is_valid = False
        if is_valid:
            valid_outputs += 1

        if rep.critic_review and rep.critic_review.approved:
            critic_approved_count += 1

        # 2. Tool call success rate
        for tr in rep.tool_traces:
            tool_calls_total += 1
            if tr.success:
                tool_calls_ok += 1

        # 3. Metric calculation accuracy (for data-backed queries)
        metric_ok = True
        if case["dataset"] != "none":
            metric_checks += 1
            metric_ok = _check_metric_accuracy(store, case, rep)
            if metric_ok:
                metric_passes += 1

        # 4. Anomaly Precision & Recall
        exp_anoms = case.get("expected_anomalies")
        anom_ok = True
        if exp_anoms is not None:
            exp_set = set(exp_anoms)
            got_set = (
                {a.anomaly_type.value for a in rep.anomaly_report.detected_anomalies}
                if rep.anomaly_report
                else set()
            )
            tp += len(exp_set & got_set)
            fp += len(got_set - exp_set)
            fn += len(exp_set - got_set)
            anom_ok = exp_set == got_set

        # 5. Evidence coverage
        ev_ok = True
        if rep.intent in {"diagnosis", "research_request"}:
            evidence_checks += 1
            has_facts = len(rep.observed_facts) > 0
            has_kb = (len(rep.citations) > 0) if rep.knowledge_available else (rep.knowledge_abstention_reason is not None)
            has_plan = True
            if rep.anomaly_report and rep.anomaly_report.detected_anomalies:
                has_plan = len(rep.auto_research_plans) > 0 and all(
                    bool(p.non_guarantee_disclaimer) for p in rep.auto_research_plans
                )
            ev_ok = has_facts and has_kb and has_plan
            if ev_ok:
                evidence_passes += 1

            multi_agent_checks += 1
            from_agents = {m.from_agent for m in rep.agent_messages}
            if {"SupervisorRouter", "AnalystAgent", "ResearcherAgent", "CriticAgent"}.issubset(from_agents) and rep.trace_id:
                multi_agent_passes += 1

        # 6. Out-of-KB abstention accuracy
        kb_ok = rep.knowledge_available == case.get("expect_knowledge_available", True)
        if case["category"] == "out_of_kb_abstention":
            abstention_total += 1
            if not rep.knowledge_available and len(rep.citations) == 0 and len(rep.literature_references) == 0:
                abstention_passes += 1
            else:
                kb_ok = False

        # 7. Literature coverage check
        lit_ok = True
        if case.get("expect_literature_citations") is True:
            lit_checks += 1
            lit_ok = len(rep.literature_references) >= 1 and all(
                p.url.startswith("https://arxiv.org/abs/") for p in rep.literature_references
            )
            if lit_ok:
                lit_passes += 1

        # 8. Case-specific task completion checks
        checks_passed = is_valid and metric_ok and anom_ok and ev_ok and kb_ok and lit_ok
        if rep.intent != case["expected_intent"]:
            checks_passed = False
        if case.get("expect_insufficient_evidence") is True:
            if not (rep.anomaly_report and len(rep.anomaly_report.insufficient_evidence_metrics) >= 4):
                checks_passed = False
        if case.get("expect_mix_shift") is True:
            if not any(bd.simpsons_paradox_suspected or bd.mix_shift_detected for bd in rep.dimension_breakdowns):
                checks_passed = False
        if case.get("expect_research_plan") is True:
            if len(rep.auto_research_plans) == 0:
                checks_passed = False
        if case.get("expect_data_warnings") is True:
            if len(rep.data_quality_warnings) == 0:
                checks_passed = False
        if case.get("expect_unverified_root_cause") is True:
            if rep.verified_root_cause is not None or len(rep.hypotheses) == 0 or len(rep.needs_verification) == 0:
                checks_passed = False
        if case.get("expect_multi_agent_collab") is True:
            from_agents = {m.from_agent for m in rep.agent_messages}
            if not {"SupervisorRouter", "AnalystAgent", "ResearcherAgent", "ExperimentDesignerAgent", "CriticAgent"}.issubset(from_agents):
                checks_passed = False
            if not rep.trace_id or len(rep.trace_spans) < 4:
                checks_passed = False
        if case.get("expect_critic_approved") is True:
            if not (rep.critic_review and rep.critic_review.approved):
                checks_passed = False
        if case.get("expect_zero_div_safe") is True:
            if rep.metric_summary is None:
                checks_passed = False
            else:
                for val in [rep.metric_summary.ctr, rep.metric_summary.cvr, rep.metric_summary.cpc, rep.metric_summary.cpm, rep.metric_summary.cpa, rep.metric_summary.roas]:
                    if val is not None and not math.isfinite(val):
                        checks_passed = False

        if checks_passed:
            tasks_completed += 1
            category_stats[case["category"]]["passed"] += 1
        category_stats[case["category"]]["total"] += 1

        case_results.append(
            {
                "case_id": case["case_id"],
                "category": case["category"],
                "passed": checks_passed,
                "intent_got": rep.intent,
                "intent_expected": case["expected_intent"],
                "anomalies_got": [a.anomaly_type.value for a in rep.anomaly_report.detected_anomalies] if rep.anomaly_report else None,
                "anomalies_expected": exp_anoms,
                "knowledge_available": rep.knowledge_available,
                "literature_count": len(rep.literature_references),
                "critic_approved": rep.critic_review.approved if rep.critic_review else None,
                "trace_id": rep.trace_id,
                "tool_calls": len(rep.tool_traces),
                "latency_ms": rep.latency_ms,
            }
        )

    total_cases = len(cases)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

    summary = {
        "mode": mode,
        "synthetic_data_disclosure": f"All metrics below are measured on AdPilot's {total_cases}-case synthetic teaching Golden Set, NOT real ByteDance/TikTok production traffic.",
        "total_cases": total_cases,
        "metrics": {
            "metric_calculation_accuracy": round(metric_passes / max(1, metric_checks), 4),
            "anomaly_detection_precision": round(precision, 4),
            "anomaly_detection_recall": round(recall, 4),
            "anomaly_tp_fp_fn": {"tp": tp, "fp": fp, "fn": fn},
            "tool_call_success_rate": round(tool_calls_ok / max(1, tool_calls_total), 4),
            "tool_calls_total": tool_calls_total,
            "structured_output_validity": round(valid_outputs / max(1, total_cases), 4),
            "evidence_coverage": round(evidence_passes / max(1, evidence_checks), 4),
            "out_of_kb_abstention_accuracy": round(abstention_passes / max(1, abstention_total), 4),
            "literature_citation_rate": round(lit_passes / max(1, lit_checks), 4),
            "multi_agent_collab_rate": round(multi_agent_passes / max(1, multi_agent_checks), 4),
            "critic_approval_rate": round(critic_approved_count / max(1, total_cases), 4),
            "task_completion_rate": round(tasks_completed / max(1, total_cases), 4),
            "latency_ms_mean": round(float(np.mean(latencies)), 2),
            "latency_ms_p50": round(float(np.percentile(latencies, 50)), 2),
            "latency_ms_p95": round(float(np.percentile(latencies, 95)), 2),
        },
        "category_breakdown": dict(category_stats),
        "cases": case_results,
    }

    out_json = PROJECT_ROOT / "eval" / "eval_results.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    _write_eval_report_md(summary, PROJECT_ROOT / "docs" / "evaluation_report.md")
    return summary


def _write_eval_report_md(summary: dict[str, Any], out_path: Path) -> None:
    m = summary["metrics"]
    n_cats = len(summary["category_breakdown"])
    lines = [
        "# AdPilot Golden Set 自动化评测报告",
        "",
        f"> **数据声明**：{summary['synthetic_data_disclosure']}",
        "",
        f"- **评测模式**：`{summary['mode']}`",
        f"- **Golden Set 样本规模**：`{summary['total_cases']}` 条（覆盖 {n_cats} 类诊断、文献研究、多智能体审校与边界场景，中英文混合提问）",
        "",
        "## 核心评测指标（真实运行实测结果）",
        "",
        "| 评测维度 | 实测数值 | 说明 |",
        "|---|---|---|",
        f"| Metric Calculation Accuracy | **{m['metric_calculation_accuracy']:.2%}** | 对比 Pandas 原始过滤重算真值（含零除 `None` 对齐） |",
        f"| Anomaly Detection Precision | **{m['anomaly_detection_precision']:.2%}** | TP={m['anomaly_tp_fp_fn']['tp']}, FP={m['anomaly_tp_fp_fn']['fp']} |",
        f"| Anomaly Detection Recall | **{m['anomaly_detection_recall']:.2%}** | TP={m['anomaly_tp_fp_fn']['tp']}, FN={m['anomaly_tp_fp_fn']['fn']} |",
        f"| Tool Call Success Rate | **{m['tool_call_success_rate']:.2%}** | 共执行 `{m['tool_calls_total']}` 次 Pydantic 强校验工具调用 |",
        f"| Structured Output Validity | **{m['structured_output_validity']:.2%}** | 校验 `DiagnosisReport` Schema 且 `verified_root_cause is None` |",
        f"| Evidence Coverage | **{m['evidence_coverage']:.2%}** | 诊断/研究案例含 Observed Facts、RAG 引用或拒答说明及免责实验方案 |",
        f"| Out-of-KB Abstention Accuracy | **{m['out_of_kb_abstention_accuracy']:.2%}** | 域外问题及未公开内部参数提问拒答准确率 |",
        f"| Literature Citation Rate | **{m['literature_citation_rate']:.2%}** | 文献研究案例命中真实可核验 ArXiv 论文比例 |",
        f"| Multi-Agent Collab Rate | **{m['multi_agent_collab_rate']:.2%}** | Supervisor/Analyst/Researcher/Critic 协作与 Trace 完整率 |",
        f"| Critic Approval Rate | **{m['critic_approval_rate']:.2%}** | 独立 CriticAgent 审校通过率 |",
        f"| Task Completion Rate | **{m['task_completion_rate']:.2%}** | 所有端到端案例综合通过率 |",
        f"| Latency (Mean / P50 / P95) | **{m['latency_ms_mean']:.1f} / {m['latency_ms_p50']:.1f} / {m['latency_ms_p95']:.1f} ms** | 含 DuckDB 查询、MAD/EWMA/CUSUM、Mix-Shift、RAG/文献检索、Multi-Agent 与 Trace |",
        "",
        "## 分场景通过率明细",
        "",
        "| 场景类别 (Category) | 通过数 / 总数 | 通过率 |",
        "|---|---|---|",
    ]
    for cat, stats in summary["category_breakdown"].items():
        rate = stats["passed"] / max(1, stats["total"])
        lines.append(f"| `{cat}` | {stats['passed']} / {stats['total']} | {rate:.1%} |")

    failed = [c for c in summary["cases"] if not c["passed"]]
    lines.append("")
    if failed:
        lines.append("## 未通过案例明细")
        for f in failed:
            lines.append(
                f"- `{f['case_id']}` ({f['category']}): intent={f['intent_got']}/{f['intent_expected']}, anomalies={f['anomalies_got']}/{f['anomalies_expected']}"
            )
    else:
        lines.append("## 未通过案例明细")
        lines.append(f"- 无未通过案例（{summary['total_cases']}/{summary['total_cases']} 全量通过）。")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AdPilot Golden Set evaluation.")
    parser.add_argument(
        "--mode",
        choices=["deterministic", "llm"],
        default="deterministic",
        help="Execution mode (default: deterministic no-key mode)",
    )
    args = parser.parse_args()
    summary = run_evaluation(mode=args.mode)
    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
