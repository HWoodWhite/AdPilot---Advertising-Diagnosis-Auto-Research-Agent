"""ResearcherAgent: Hybrid RAG knowledge retrieval, automated ArXiv literature search, and hypothesis synthesis."""

from __future__ import annotations

import time
from typing import Optional

from adpilot.llm.client import LLMDiagnosisPayload, OpenAICompatibleClient
from adpilot.observability.tracer import ActiveTrace
from adpilot.schemas.anomaly import AnomalyReport, FunnelStage
from adpilot.schemas.metrics import DimensionBreakdownResult, MetricSummary
from adpilot.schemas.rag import LiteratureSearchResult, RetrievalResult
from adpilot.schemas.report import AgentMessage, HypothesisItem
from adpilot.tools.registry import AdToolRegistry


def _fmt_pct(v: Optional[float]) -> str:
    return f"{v:.2%}" if v is not None else "N/A"


def _fmt_num(v: Optional[float], dec: int = 2) -> str:
    return f"{v:.{dec}f}" if v is not None else "N/A"


class ResearcherAgent:
    """Retrieves domain KB + ArXiv literature and synthesizes evidence-grounded hypotheses."""

    role_name = "ResearcherAgent"

    def __init__(
        self,
        tools: AdToolRegistry,
        llm: OpenAICompatibleClient,
    ) -> None:
        self.tools = tools
        self.llm = llm

    def run(self, state: dict, trace: ActiveTrace) -> dict:
        t0 = time.perf_counter()
        parsed = state["parsed_intent"]
        lang = parsed.language
        ms: Optional[MetricSummary] = state.get("metric_summary")
        report: Optional[AnomalyReport] = state.get("anomaly_report")
        breakdowns: list[DimensionBreakdownResult] = state.get("dimension_breakdowns", [])
        traces = list(state.get("tool_traces", []))
        messages = list(state.get("agent_messages", []))

        with trace.span(
            name="researcher_rag_and_literature",
            span_type="agent",
            agent_role=self.role_name,
            input_summary=f"intent={parsed.intent}, scope={state['scope']}",
        ) as sp:
            # 1. Knowledge Retrieval (skip only for pure metric_query)
            retrieval_res: Optional[RetrievalResult] = None
            lit_res: Optional[LiteratureSearchResult] = None

            if parsed.intent != "metric_query":
                rag_terms = [state["query"]]
                funnel_hints: list[str] = []
                if report and report.detected_anomalies:
                    rag_terms.extend([a.anomaly_type.value for a in report.detected_anomalies])
                if report and report.possible_causes:
                    funnel_hints.extend([c.funnel_stage.value for c in report.possible_causes])
                if any(b.simpsons_paradox_suspected or b.mix_shift_detected for b in breakdowns):
                    rag_terms.append("辛普森悖论 Mix-Shift 流量结构漂移")
                    funnel_hints.append(FunnelStage.traffic_mix_shift.value)
                if report and len(report.insufficient_evidence_metrics) >= 4:
                    rag_terms.append("小样本 Insufficient Evidence 冷启动")
                if parsed.intent in {"diagnosis", "research_request"}:
                    rag_terms.append("广告诊断 A/B实验 MDE")

                rag_query = (
                    state["query"] if parsed.intent == "knowledge_qa" else " ".join(rag_terms)
                )
                r_out, r_trace = self.tools.retrieve_ad_knowledge(
                    {"query": rag_query, "top_k": 4},
                    node_name="researcher_agent",
                    step_order=len(traces) + 1,
                )
                traces.append(r_trace)
                retrieval_res = r_out.retrieval

                # 2. Automated Literature Research (only when KB has coverage or explicit literature/diagnosis request)
                lit_query = (
                    state["query"]
                    if parsed.intent == "knowledge_qa"
                    else f"{state['query']} {' '.join(funnel_hints)}"
                )
                if parsed.intent == "knowledge_qa" and not retrieval_res.has_sufficient_knowledge:
                    # Respect OOD abstention consistently across KB & literature
                    l_out, l_trace = self.tools.search_ad_literature(
                        {
                            "query": state["query"],
                            "funnel_stages": [],
                            "top_k": 3,
                            "enable_live_arxiv": bool(state.get("enable_live_arxiv", False)),
                            "language": lang,
                        },
                        node_name="researcher_agent",
                        step_order=len(traces) + 1,
                    )
                    traces.append(l_trace)
                    lit_res = l_out.result
                else:
                    l_out, l_trace = self.tools.search_ad_literature(
                        {
                            "query": lit_query,
                            "funnel_stages": list(dict.fromkeys(funnel_hints)),
                            "top_k": 3,
                            "enable_live_arxiv": bool(state.get("enable_live_arxiv", False)),
                            "language": lang,
                        },
                        node_name="researcher_agent",
                        step_order=len(traces) + 1,
                    )
                    traces.append(l_trace)
                    lit_res = l_out.result

            # 3. Synthesize facts, ranked hypotheses, needs_verification, and summary
            synth = self._synthesize(
                state=state,
                ms=ms,
                report=report,
                breakdowns=breakdowns,
                rag=retrieval_res,
                lit=lit_res,
            )
            sp["output_summary"] = (
                f"hypotheses={len(synth['hypotheses'])}, "
                f"kb_citations={len(retrieval_res.citations) if retrieval_res else 0}, "
                f"papers={len(lit_res.papers) if lit_res else 0}"
            )

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        needs_exp = (
            parsed.intent in {"diagnosis", "research_request"}
            and report is not None
            and (
                parsed.intent == "research_request"
                or len(report.detected_anomalies) > 0
                or len(report.insufficient_evidence_metrics) >= 4
            )
        )
        messages.append(
            AgentMessage(
                step=len(messages) + 1,
                from_agent=self.role_name,
                to_agent="ExperimentDesignerAgent" if needs_exp else "CriticAgent",
                stage="knowledge_literature_and_hypotheses",
                summary=synth["executive_summary"][:160],
                latency_ms=elapsed,
            )
        )

        return {
            "retrieval_result": retrieval_res,
            "literature_result": lit_res,
            "tool_traces": traces,
            "agent_messages": messages,
            **synth,
        }

    def _synthesize(
        self,
        state: dict,
        ms: Optional[MetricSummary],
        report: Optional[AnomalyReport],
        breakdowns: list[DimensionBreakdownResult],
        rag: Optional[RetrievalResult],
        lit: Optional[LiteratureSearchResult],
    ) -> dict:
        parsed = state["parsed_intent"]
        lang = parsed.language
        observed_facts: list[str] = []
        hypotheses: list[HypothesisItem] = []
        needs_verification: list[str] = []

        # Knowledge QA path
        if parsed.intent == "knowledge_qa":
            if rag and rag.has_sufficient_knowledge and rag.citations:
                top_snippets = "；".join(
                    f"[{c.title} - {c.section}] {c.snippet}" for c in rag.citations[:2]
                )
                det_summary = (
                    f"根据广告领域知识库检索结果（共匹配 {len(rag.citations)} 条文档片段）：{top_snippets}"
                    if lang == "zh"
                    else f"Based on curated advertising knowledge ({len(rag.citations)} source snippet(s)): {top_snippets}"
                )
                observed_facts = [
                    f"[{c.doc_id} | {c.section} | v{c.version}] {c.snippet}"
                    for c in rag.citations
                ]
            else:
                reason = rag.abstention_reason if rag else "No matching knowledge found."
                det_summary = (
                    f"知识库暂无足够依据回答该问题（拒答原因：{reason}）。本系统仅包含公开教学用广告基础理论，不包含内部私有参数或域外资讯。"
                    if lang == "zh"
                    else f"Insufficient knowledge in local curated KB to answer this query ({reason}). AdPilot only covers public educational advertising principles and abstains outside its scope."
                )
                needs_verification.append(
                    "请补充相关公开领域文档或核查外部权威来源。"
                    if lang == "zh"
                    else "Provide authoritative domain documentation or verify external sources."
                )
            if lit and lit.has_relevant_papers:
                for p in lit.papers[:2]:
                    observed_facts.append(
                        f"[ArXiv {p.arxiv_id} ({p.year})] {p.title}: {p.summary}"
                    )
            return {
                "executive_summary": det_summary,
                "deterministic_summary": det_summary,
                "observed_facts": observed_facts,
                "hypotheses": [],
                "needs_verification": needs_verification,
                "verified_root_cause": None,
                "repair_applied": False,
                "repair_notes": [],
            }

        # Data-backed Observed Facts
        if ms is not None:
            if lang == "zh":
                observed_facts.append(
                    f"统计范围 {state['scope']}（{ms.date_start or 'N/A'} ~ {ms.date_end or 'N/A'}）："
                    f"Impressions={ms.impressions:,}, Clicks={ms.clicks:,}, Conversions={ms.conversions:,}, "
                    f"Spend={ms.spend:,.2f}, Revenue={ms.revenue:,.2f}。"
                )
                observed_facts.append(
                    f"核心比率指标：CTR={_fmt_pct(ms.ctr)}, CVR={_fmt_pct(ms.cvr)}, "
                    f"CPC={_fmt_num(ms.cpc)}, CPM={_fmt_num(ms.cpm)}, CPA={_fmt_num(ms.cpa)}, ROAS={_fmt_num(ms.roas)}。"
                )
            else:
                observed_facts.append(
                    f"Scope {state['scope']} ({ms.date_start or 'N/A'} to {ms.date_end or 'N/A'}): "
                    f"Impressions={ms.impressions:,}, Clicks={ms.clicks:,}, Conversions={ms.conversions:,}, "
                    f"Spend={ms.spend:,.2f}, Revenue={ms.revenue:,.2f}."
                )
                observed_facts.append(
                    f"Core KPIs: CTR={_fmt_pct(ms.ctr)}, CVR={_fmt_pct(ms.cvr)}, "
                    f"CPC={_fmt_num(ms.cpc)}, CPM={_fmt_num(ms.cpm)}, CPA={_fmt_num(ms.cpa)}, ROAS={_fmt_num(ms.roas)}."
                )

        if parsed.intent == "metric_query":
            det_summary = " ".join(observed_facts)
            return {
                "executive_summary": det_summary,
                "deterministic_summary": det_summary,
                "observed_facts": observed_facts,
                "hypotheses": [],
                "needs_verification": [],
                "verified_root_cause": None,
                "repair_applied": False,
                "repair_notes": [],
            }

        mix_bd = next(
            (b for b in breakdowns if b.simpsons_paradox_suspected or b.mix_shift_detected),
            None,
        )
        if report:
            for a in report.detected_anomalies:
                methods = (
                    f", methods={','.join(a.detection_methods_triggered)}"
                    if a.detection_methods_triggered
                    else ""
                )
                observed_facts.append(
                    f"[Observed Anomaly] {a.factual_summary} (change_start={a.change_start_date}{methods})"
                )
            if report.insufficient_evidence_metrics:
                observed_facts.append(
                    f"[Insufficient Evidence] {len(report.insufficient_evidence_metrics)} metric(s) skipped due to sample-size gates: "
                    + "; ".join(
                        f"{m.metric.upper()}({m.insufficient_evidence_reason})"
                        for m in report.insufficient_evidence_metrics[:2]
                    )
                )

        for bd in breakdowns:
            if bd.mix_shift_detected or bd.simpsons_paradox_suspected:
                observed_facts.append(f"[Mix-Shift / Decomposition] {bd.summary_note}")
            elif bd.top_contributors:
                top = bd.top_contributors[0]
                observed_facts.append(
                    f"[Dimension Driver - {bd.dimension}] Top segment '{top.segment_value}' "
                    f"(weight {top.baseline_weight:.1%} -> {top.current_weight:.1%}, total_impact={top.total_impact:+.6f})."
                )

        rank = 1
        if mix_bd is not None:
            top_seg = (
                mix_bd.top_contributors[0].segment_value
                if mix_bd.top_contributors
                else "N/A"
            )
            hypotheses.append(
                HypothesisItem(
                    priority_rank=rank,
                    title=(
                        f"流量结构漂移 / 辛普森悖论（{mix_bd.dimension} 维度的 {top_seg} 占比大幅变化）"
                        if lang == "zh"
                        else f"Traffic Mix-Shift / Simpson's Paradox ({mix_bd.dimension} shift led by {top_seg})"
                    ),
                    funnel_stage=FunnelStage.traffic_mix_shift,
                    explanation=mix_bd.summary_note,
                    confidence="high",
                    supporting_evidence=[mix_bd.summary_note],
                    needs_verification=[
                        "Verify whether budget allocation, geo targeting, or upstream recall shifted traffic share intentionally."
                        if lang == "en"
                        else "核查预算分配、地域定向或上游召回策略是否主动调整了各切片流量占比。"
                    ],
                )
            )
            rank += 1

        if report:
            for pc in report.possible_causes:
                conf = pc.confidence
                if (
                    mix_bd
                    and mix_bd.simpsons_paradox_suspected
                    and pc.funnel_stage == FunnelStage.creative
                ):
                    conf = "low"
                hypotheses.append(
                    HypothesisItem(
                        priority_rank=rank,
                        title=pc.hypothesis,
                        funnel_stage=pc.funnel_stage,
                        explanation=pc.rationale,
                        confidence=conf,
                        supporting_evidence=pc.supporting_signals,
                        needs_verification=pc.missing_checks,
                    )
                )
                rank += 1
                needs_verification.extend(pc.missing_checks)

        needs_verification = list(dict.fromkeys(needs_verification))
        if not needs_verification and report and report.detected_anomalies:
            needs_verification.append(
                "Check upstream ranking logs, creative frequency caps, and MMP/pixel attribution events before concluding root cause."
                if lang == "en"
                else "在得出最终业务根因前，需核对精排日志、创意频控记录及 MMP/Pixel 归因回传状态。"
            )

        if report and not report.detected_anomalies and len(report.insufficient_evidence_metrics) >= 4:
            det_summary = (
                f"对 {state['scope']} 的检测结果：当前样本量或观测天数不足（{len(report.insufficient_evidence_metrics)} 项核心指标触发 Insufficient Evidence 门禁），"
                f"暂不能做出可靠的异常或根因结论，建议继续积累样本后再评估。"
                if lang == "zh"
                else f"Diagnosis for {state['scope']}: Insufficient Evidence ({len(report.insufficient_evidence_metrics)} metrics below minimum sample/day thresholds). Accumulate more traffic before concluding anomalies or root causes."
            )
        elif report and not report.detected_anomalies:
            det_summary = (
                f"对 {state['scope']} 的检测结果：对比基线期（{report.baseline_start}~{report.baseline_end}）与近期（{report.current_start}~{report.current_end}），"
                f"六项核心指标均处于正常统计波动范围内，未发现显著异常（CTR={_fmt_pct(ms.ctr if ms else None)}, CVR={_fmt_pct(ms.cvr if ms else None)}, ROAS={_fmt_num(ms.roas if ms else None)}）。"
                if lang == "zh"
                else f"Diagnosis for {state['scope']}: All 6 monitored KPIs remain within normal statistical baselines between {report.baseline_start}..{report.baseline_end} and {report.current_start}..{report.current_end}; no anomalies detected."
            )
        elif report:
            anom_desc = "、".join(
                f"{a.metric.upper()} ({a.pct_change:+.1%})"
                if a.pct_change is not None
                else a.metric.upper()
                for a in report.detected_anomalies
            )
            top_hyp = hypotheses[0].title if hypotheses else "待补充定位"
            if lang == "zh":
                det_summary = (
                    f"对 {state['scope']} 检测到 {len(report.detected_anomalies)} 项观测异常：{anom_desc}"
                    f"（对比 {report.baseline_start}~{report.baseline_end} vs {report.current_start}~{report.current_end}）。"
                    f"首要候选假设（尚未证实为最终根因）：{top_hyp}。建议通过下游实验与日志核验确认。"
                )
            else:
                det_summary = (
                    f"Detected {len(report.detected_anomalies)} observed anomaly(ies) on {state['scope']}: {anom_desc} "
                    f"(baseline {report.baseline_start}..{report.baseline_end} vs current {report.current_start}..{report.current_end}). "
                    f"Top unverified candidate hypothesis: {top_hyp}. Confirm via logs and controlled A/B experimentation."
                )
        else:
            det_summary = " ".join(observed_facts)

        exec_summary = det_summary
        repair_applied = False
        repair_notes: list[str] = []

        if state.get("mode") == "llm" and self.llm.is_available:
            sys_prompt = (
                "You are AdPilot ResearcherAgent, a rigorous Advertising Diagnosis Assistant. "
                "Synthesize the EXACT deterministic facts provided without inventing numbers, "
                "never claim a verified root cause from observational data, and never guarantee ROI lifts. "
                f"Respond in {'Chinese' if lang == 'zh' else 'English'} as JSON matching the schema: "
                "{executive_summary: str, hypothesis_titles: list[str], hypothesis_explanations: list[str], additional_verification_checks: list[str]}."
            )
            lit_ctx = ""
            if lit and lit.papers:
                lit_ctx = "\nLiterature References:\n" + "\n".join(
                    f"- {p.title} (arXiv:{p.arxiv_id}, {p.year}): {p.summary}"
                    for p in lit.papers[:2]
                )
            usr_prompt = (
                f"User Query: {state['query']}\n"
                f"Observed Facts:\n"
                + "\n".join(f"- {f}" for f in observed_facts)
                + "\nCandidate Hypotheses:\n"
                + "\n".join(f"- {h.title}: {h.explanation}" for h in hypotheses[:3])
                + lit_ctx
            )
            llm_obj, llm_repaired, err = self.llm.generate_structured_json(
                sys_prompt, usr_prompt, LLMDiagnosisPayload
            )
            if llm_obj is not None:
                exec_summary = llm_obj.executive_summary
                if llm_repaired:
                    repair_applied = True
                    repair_notes.append("LLM JSON output repaired on retry.")
                if llm_obj.additional_verification_checks:
                    needs_verification.extend(llm_obj.additional_verification_checks)
            elif err:
                repair_applied = True
                repair_notes.append(
                    f"LLM synthesis failed ({err}); fell back to deterministic summary."
                )

        return {
            "executive_summary": exec_summary,
            "deterministic_summary": det_summary,
            "observed_facts": observed_facts,
            "hypotheses": hypotheses,
            "needs_verification": list(dict.fromkeys(needs_verification)),
            "verified_root_cause": None,
            "repair_applied": repair_applied,
            "repair_notes": repair_notes,
        }
