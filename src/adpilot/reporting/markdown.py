"""Markdown report exporter for DiagnosisReport (supports Chinese and English)."""

from __future__ import annotations

from adpilot.schemas.report import DiagnosisReport


def render_markdown_report(report: DiagnosisReport) -> str:
    zh = report.language == "zh"
    lines: list[str] = []

    lines.append(
        f"# AdPilot 广告诊断与实验研究报告"
        if zh
        else "# AdPilot Advertising Diagnosis & Auto Research Report"
    )
    lines.append("")
    lines.append(f"- **{'提问' if zh else 'Query'}**: {report.query}")
    lines.append(f"- **{'分析范围' if zh else 'Scope'}**: `{report.scope}`")
    lines.append(
        f"- **{'运行模式 / 意图' if zh else 'Mode / Intent'}**: `{report.mode}` / `{report.intent}`"
    )
    lines.append(f"- **{'耗时' if zh else 'Latency'}**: `{report.latency_ms:.1f} ms`")
    if report.trace_id:
        lines.append(
            f"- **Trace ID**: `{report.trace_id}` (`langfuse_exported={report.langfuse_exported}`)"
        )
    lines.append("")

    lines.append(f"## {'核心结论摘要' if zh else 'Executive Summary'}")
    lines.append(report.executive_summary)
    lines.append("")

    lines.append(
        f"## {'已核实根因状态 (Epistemic Guard)' if zh else 'Verified Root Cause Status'}"
    )
    lines.append(
        f"- **verified_root_cause**: `{report.verified_root_cause}` "
        + (
            "（严格区分观测异常与已确认根因：观测数据与相关性分析不能直接作为已证实业务根因。）"
            if zh
            else "(Strict epistemic boundary: observational anomalies cannot be asserted as verified root causes without logs/experiments.)"
        )
    )
    lines.append("")

    if report.observed_facts:
        lines.append(f"## {'已观察到的事实 (Observed Facts)' if zh else 'Observed Facts'}")
        for f in report.observed_facts:
            lines.append(f"- {f}")
        lines.append("")

    if report.anomaly_report and report.anomaly_report.detected_anomalies:
        lines.append(f"## {'异常检测结果 (Observed Anomalies)' if zh else 'Detected Anomalies'}")
        lines.append(
            "| Metric | Type | Baseline | Current | Pct Change | Z-Score | MAD Z | CUSUM CP | Methods | Start Date |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for a in report.anomaly_report.detected_anomalies:
            b_s = f"{a.baseline_value:.4f}" if a.baseline_value is not None else "N/A"
            c_s = f"{a.current_value:.4f}" if a.current_value is not None else "N/A"
            p_s = f"{a.pct_change:+.1%}" if a.pct_change is not None else "N/A"
            z_s = f"{a.z_score:+.2f}" if a.z_score is not None else "N/A"
            mad_s = f"{a.modified_z_score:+.2f}" if a.modified_z_score is not None else "N/A"
            cp_s = a.cusum_changepoint_date or "N/A"
            m_s = ", ".join(a.detection_methods_triggered) or "N/A"
            lines.append(
                f"| {a.metric.upper()} | `{a.anomaly_type.value}` | {b_s} | {c_s} | {p_s} | {z_s} | {mad_s} | {cp_s} | {m_s} | {a.change_start_date or 'N/A'} |"
            )
        lines.append("")

    if report.dimension_breakdowns:
        lines.append(
            f"## {'多维拆解与 Mix-Shift 分析' if zh else 'Dimension Breakdown & Mix-Shift Analysis'}"
        )
        for bd in report.dimension_breakdowns:
            lines.append(f"### {bd.dimension} ({bd.metric.upper()})")
            lines.append(f"- {bd.summary_note}")
            if bd.top_contributors:
                lines.append(
                    "- Top segments: "
                    + ", ".join(
                        f"`{s.segment_value}` (wt {s.baseline_weight:.1%}->{s.current_weight:.1%}, impact={s.total_impact:+.5f})"
                        for s in bd.top_contributors[:3]
                    )
                )
        lines.append("")

    if report.hypotheses:
        lines.append(
            f"## {'候选诊断假设 (Unverified Hypotheses)' if zh else 'Candidate Hypotheses (Unverified)'}"
        )
        for h in report.hypotheses:
            lines.append(
                f"### #{h.priority_rank} [{h.funnel_stage.value} | confidence={h.confidence}] {h.title}"
            )
            lines.append(h.explanation)
            if h.supporting_evidence:
                lines.append(
                    f"- **{'支持信号' if zh else 'Supporting Signals'}**: "
                    + "; ".join(h.supporting_evidence)
                )
            if h.needs_verification:
                lines.append(
                    f"- **{'待核验项' if zh else 'Needs Verification'}**: "
                    + "; ".join(h.needs_verification)
                )
        lines.append("")

    if report.needs_verification:
        lines.append(f"## {'仍需验证的信息 (Needs Verification)' if zh else 'Needs Verification'}")
        for item in report.needs_verification:
            lines.append(f"- {item}")
        lines.append("")

    if report.auto_research_plans:
        lines.append(
            f"## {'Auto Research 实验建议' if zh else 'Auto Research Experiment Proposals'}"
        )
        for idx, p in enumerate(report.auto_research_plans, 1):
            est = p.sample_size_estimate
            lines.append(f"### {idx}. {p.title} (`{p.funnel_stage.value}`)")
            lines.append(f"- **Hypothesis**: {p.hypothesis}")
            lines.append(f"- **Evidence**: {'; '.join(p.evidence)}")
            lines.append(f"- **Experiment Design**: {p.experiment_design}")
            lines.append(f"- **Primary Metric**: {p.primary_metric}")
            lines.append(f"- **Guardrail Metrics**: {', '.join(p.guardrail_metrics)}")
            lines.append(
                f"- **Sample Size & Duration (MDE={est.relative_mde:.0%}, alpha={est.alpha}, power={est.power})**: "
                f"per_arm={est.required_sample_per_arm}, total={est.required_total_sample}, "
                f"estimated_days={est.estimated_days} ({est.feasibility_note})"
            )
            lines.append(f"- **Expected Interpretation**: {p.expected_interpretation}")
            lines.append(f"- **Rollback Criteria**: {p.rollback_criteria}")
            lines.append(f"- *{p.non_guarantee_disclaimer}*")
            lines.append("")

    if report.literature_references:
        lines.append(
            f"## {'自动文献调研参考 (ArXiv References)' if zh else 'Automated Literature References (ArXiv)'}"
        )
        for p in report.literature_references:
            authors = ", ".join(p.authors[:3])
            lines.append(
                f"- **[{p.title}]({p.url})** (`arXiv:{p.arxiv_id}`, {p.year}, {authors}, `{p.source}`): {p.summary}"
            )
        lines.append("")

    if report.citations:
        lines.append(f"## {'广告知识库引用 (RAG Citations)' if zh else 'Knowledge Citations'}")
        for c in report.citations:
            lines.append(
                f"- **[{c.doc_id} v{c.version}] {c.title} — {c.section}** (score={c.score:.3f}, `{c.source_type}`): {c.snippet}"
            )
        lines.append("")
    elif not report.knowledge_available:
        lines.append(f"## {'知识库检索状态' if zh else 'Knowledge Retrieval Status'}")
        lines.append(f"- {report.knowledge_abstention_reason}")
        lines.append("")

    if report.agent_messages or report.critic_review:
        lines.append(
            f"## {'多智能体协作与 Critic 审校' if zh else 'Multi-Agent Collaboration & Critic Review'}"
        )
        if report.critic_review:
            cr = report.critic_review
            lines.append(
                f"- **Critic Verdict**: `approved={cr.approved}`, `revision_round={cr.revision_round}`, `scores={cr.scores}` — {cr.critique_summary}"
            )
        for m in report.agent_messages:
            lines.append(
                f"- Step {m.step}: `{m.from_agent}` -> `{m.to_agent}` (`{m.stage}`, `{m.latency_ms:.1f} ms`): {m.summary}"
            )
        lines.append("")

    if report.data_quality_warnings:
        lines.append(f"## {'数据质量提示' if zh else 'Data Quality Warnings'}")
        for w in report.data_quality_warnings:
            lines.append(f"- {w}")
        lines.append("")

    if report.tool_traces:
        lines.append(f"## {'工具调用链路 (Tool Call Trace)' if zh else 'Tool Call Trace'}")
        lines.append("| # | Node | Tool | Success | Latency (ms) | Summary |")
        lines.append("|---|---|---|---|---|---|")
        for t in report.tool_traces:
            lines.append(
                f"| {t.step_order} | `{t.node_name}` | `{t.tool_name}` | {t.success} | {t.latency_ms:.2f} | {t.summary} |"
            )
        lines.append("")

    return "\n".join(lines)
