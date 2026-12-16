"""LangGraph StateGraph orchestrating Diagnosis Agent & Auto Research Agent."""

from __future__ import annotations

import time
from typing import Literal, Optional
from langgraph.graph import END, StateGraph

from adpilot.agent.intent import ParsedIntent, parse_intent
from adpilot.agent.state import AdPilotGraphState
from adpilot.agent.validator import validate_and_repair_report
from adpilot.config import Settings, get_settings
from adpilot.data.store import AdDataStore
from adpilot.llm.client import LLMDiagnosisPayload, OpenAICompatibleClient
from adpilot.rag.retriever import AdKnowledgeRetriever
from adpilot.schemas.anomaly import AnomalyReport, AnomalyStatus, AnomalyType, FunnelStage
from adpilot.schemas.metrics import DimensionBreakdownResult, MetricSummary
from adpilot.schemas.report import DiagnosisReport, HypothesisItem, ToolTraceEntry
from adpilot.tools.registry import AdToolRegistry


def _fmt_pct(v: Optional[float]) -> str:
    return f"{v:.2%}" if v is not None else "N/A"


def _fmt_num(v: Optional[float], dec: int = 2) -> str:
    return f"{v:.{dec}f}" if v is not None else "N/A"


class AdPilotAgent:
    """Constrained dual-role LangGraph workflow (Diagnosis Agent + Auto Research Agent)."""

    def __init__(
        self,
        store: AdDataStore,
        retriever: Optional[AdKnowledgeRetriever] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store
        self.retriever = retriever or AdKnowledgeRetriever(settings=self.settings)
        self.tools = AdToolRegistry(store=self.store, retriever=self.retriever)
        self.llm = OpenAICompatibleClient(settings=self.settings)
        self._graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AdPilotGraphState)

        graph.add_node("intent_analysis", self._node_intent_analysis)
        graph.add_node("metric_query", self._node_metric_query)
        graph.add_node("anomaly_detection", self._node_anomaly_detection)
        graph.add_node("dimension_breakdown", self._node_dimension_breakdown)
        graph.add_node("knowledge_retrieval", self._node_knowledge_retrieval)
        graph.add_node("diagnosis_synthesis", self._node_diagnosis_synthesis)
        graph.add_node("auto_research", self._node_auto_research)
        graph.add_node("evidence_validation", self._node_evidence_validation)

        graph.set_entry_point("intent_analysis")

        graph.add_conditional_edges(
            "intent_analysis",
            self._route_after_intent,
            {
                "knowledge_only": "knowledge_retrieval",
                "data_flow": "metric_query",
            },
        )
        graph.add_conditional_edges(
            "metric_query",
            self._route_after_metrics,
            {
                "synthesize_only": "diagnosis_synthesis",
                "diagnose": "anomaly_detection",
            },
        )
        graph.add_edge("anomaly_detection", "dimension_breakdown")
        graph.add_edge("dimension_breakdown", "knowledge_retrieval")
        graph.add_edge("knowledge_retrieval", "diagnosis_synthesis")
        graph.add_conditional_edges(
            "diagnosis_synthesis",
            self._route_after_synthesis,
            {
                "run_research": "auto_research",
                "skip_research": "evidence_validation",
            },
        )
        graph.add_edge("auto_research", "evidence_validation")
        graph.add_edge("evidence_validation", END)

        return graph.compile()

    def run(
        self,
        query: str,
        mode: Optional[Literal["deterministic", "llm"]] = None,
        campaign_id: Optional[str] = None,
        country: Optional[str] = None,
        device: Optional[str] = None,
        date_start: Optional[str] = None,
        date_end: Optional[str] = None,
    ) -> DiagnosisReport:
        resolved_mode: Literal["deterministic", "llm"] = mode or (
            "llm" if self.llm.is_available else "deterministic"
        )
        initial_state: AdPilotGraphState = {
            "query": query,
            "mode": resolved_mode,
            "override_campaign_id": campaign_id,
            "override_country": country,
            "override_device": device,
            "override_date_start": date_start,
            "override_date_end": date_end,
            "started_at": time.perf_counter(),
            "tool_traces": [],
            "dimension_breakdowns": [],
            "observed_facts": [],
            "hypotheses": [],
            "needs_verification": [],
            "auto_research_plans": [],
            "repair_applied": False,
            "repair_notes": [],
        }
        out_state = self._graph.invoke(initial_state)
        return out_state["final_report"]

    # ---- Routing ----
    @staticmethod
    def _route_after_intent(state: AdPilotGraphState) -> str:
        intent = state["parsed_intent"].intent
        return "knowledge_only" if intent == "knowledge_qa" else "data_flow"

    @staticmethod
    def _route_after_metrics(state: AdPilotGraphState) -> str:
        intent = state["parsed_intent"].intent
        return "synthesize_only" if intent == "metric_query" else "diagnose"

    @staticmethod
    def _route_after_synthesis(state: AdPilotGraphState) -> str:
        intent = state["parsed_intent"].intent
        if intent in {"knowledge_qa", "metric_query"}:
            return "skip_research"
        anom = state.get("anomaly_report")
        if anom is None:
            return "skip_research"
        if intent == "research_request" or len(anom.detected_anomalies) > 0 or len(anom.insufficient_evidence_metrics) >= 4:
            return "run_research"
        return "skip_research"

    # ---- Graph Nodes ----
    def _node_intent_analysis(self, state: AdPilotGraphState) -> dict:
        parsed = parse_intent(
            query=state["query"],
            store=self.store,
            override_campaign_id=state.get("override_campaign_id"),
            override_country=state.get("override_country"),
            override_device=state.get("override_device"),
            override_date_start=state.get("override_date_start"),
            override_date_end=state.get("override_date_end"),
        )
        scope = parsed.campaign_id or "ALL_CAMPAIGNS"
        if parsed.country:
            scope += f" | country={parsed.country}"
        if parsed.device:
            scope += f" | device={parsed.device}"
        return {"parsed_intent": parsed, "scope": scope}

    def _node_metric_query(self, state: AdPilotGraphState) -> dict:
        parsed = state["parsed_intent"]
        traces = list(state.get("tool_traces", []))
        step_idx = len(traces) + 1

        q_out, q_trace = self.tools.query_campaign_metrics(
            {
                "campaign_id": parsed.campaign_id,
                "country": parsed.country,
                "device": parsed.device,
                "date_start": parsed.date_start,
                "date_end": parsed.date_end,
                "group_by": ["campaign_id"] if not parsed.campaign_id else [],
            },
            node_name="metric_query",
            step_order=step_idx,
        )
        traces.append(q_trace)

        return {
            "metric_summary": q_out.summary,
            "grouped_rows": q_out.grouped_rows,
            "tool_traces": traces,
        }

    def _node_anomaly_detection(self, state: AdPilotGraphState) -> dict:
        parsed = state["parsed_intent"]
        traces = list(state.get("tool_traces", []))

        a_out, a_trace = self.tools.detect_anomalies(
            {
                "campaign_id": parsed.campaign_id,
                "country": parsed.country,
                "device": parsed.device,
                "reference_end_date": parsed.date_end,
            },
            node_name="anomaly_detection",
            step_order=len(traces) + 1,
        )
        traces.append(a_trace)
        report = a_out.report

        period_comp = None
        if report.baseline_start and report.current_start:
            c_out, c_trace = self.tools.compare_periods(
                {
                    "campaign_id": parsed.campaign_id,
                    "country": parsed.country,
                    "device": parsed.device,
                    "baseline_start": report.baseline_start,
                    "baseline_end": report.baseline_end,
                    "current_start": report.current_start,
                    "current_end": report.current_end,
                },
                node_name="anomaly_detection",
                step_order=len(traces) + 1,
            )
            traces.append(c_trace)
            period_comp = c_out.comparison

        return {
            "anomaly_report": report,
            "period_comparison": period_comp,
            "tool_traces": traces,
        }

    def _node_dimension_breakdown(self, state: AdPilotGraphState) -> dict:
        parsed = state["parsed_intent"]
        report = state.get("anomaly_report")
        traces = list(state.get("tool_traces", []))
        if not report or not report.baseline_start or not report.current_start:
            return {"dimension_breakdowns": []}

        # Choose target metrics based on detected anomalies (or focus metric / ctr default)
        detected_types = {a.anomaly_type for a in report.detected_anomalies}
        target_metric: Literal["ctr", "cvr", "cpa", "roas", "impressions", "spend"] = "ctr"
        if AnomalyType.cvr_drop in detected_types:
            target_metric = "cvr"
        elif AnomalyType.ctr_drop in detected_types:
            target_metric = "ctr"
        elif AnomalyType.cpa_spike in detected_types:
            target_metric = "cpa"
        elif AnomalyType.roas_drop in detected_types:
            target_metric = "roas"
        elif AnomalyType.impressions_drop in detected_types:
            target_metric = "impressions"
        elif AnomalyType.spend_spike in detected_types:
            target_metric = "spend"
        elif parsed.focus_metrics:
            for fm in parsed.focus_metrics:
                if fm in {"ctr", "cvr", "cpa", "roas", "impressions", "spend"}:
                    target_metric = fm  # type: ignore[assignment]
                    break

        dims_to_run: list[Literal["country", "device", "creative_id", "ad_group_id"]] = [
            "country",
            "device",
            "creative_id",
            "ad_group_id",
        ]
        breakdowns: list[DimensionBreakdownResult] = []
        for dim in dims_to_run:
            bd_out, bd_trace = self.tools.analyze_dimension_breakdown(
                {
                    "campaign_id": parsed.campaign_id,
                    "dimension": dim,
                    "metric": target_metric,
                    "baseline_start": report.baseline_start,
                    "baseline_end": report.baseline_end,
                    "current_start": report.current_start,
                    "current_end": report.current_end,
                },
                node_name="dimension_breakdown",
                step_order=len(traces) + 1,
            )
            traces.append(bd_trace)
            breakdowns.append(bd_out.breakdown)

        return {"dimension_breakdowns": breakdowns, "tool_traces": traces}

    def _node_knowledge_retrieval(self, state: AdPilotGraphState) -> dict:
        parsed = state["parsed_intent"]
        report = state.get("anomaly_report")
        breakdowns = state.get("dimension_breakdowns", [])
        traces = list(state.get("tool_traces", []))

        # Compose rich retrieval query combining user question + observed signals
        rag_terms = [state["query"]]
        if report and report.detected_anomalies:
            rag_terms.extend([a.anomaly_type.value for a in report.detected_anomalies])
        if any(b.simpsons_paradox_suspected or b.mix_shift_detected for b in breakdowns):
            rag_terms.append("辛普森悖论 Mix-Shift 流量结构漂移")
        if report and len(report.insufficient_evidence_metrics) >= 4:
            rag_terms.append("小样本 Insufficient Evidence 冷启动")
        if parsed.intent in {"diagnosis", "research_request"}:
            rag_terms.append("广告诊断 A/B实验 MDE")

        rag_query = " ".join(rag_terms) if parsed.intent != "knowledge_qa" else state["query"]
        r_out, r_trace = self.tools.retrieve_ad_knowledge(
            {"query": rag_query, "top_k": 4},
            node_name="knowledge_retrieval",
            step_order=len(traces) + 1,
        )
        traces.append(r_trace)
        return {"retrieval_result": r_out.retrieval, "tool_traces": traces}

    def _node_diagnosis_synthesis(self, state: AdPilotGraphState) -> dict:
        parsed = state["parsed_intent"]
        lang = parsed.language
        ms: Optional[MetricSummary] = state.get("metric_summary")
        report: Optional[AnomalyReport] = state.get("anomaly_report")
        breakdowns: list[DimensionBreakdownResult] = state.get("dimension_breakdowns", [])
        rag = state.get("retrieval_result")

        observed_facts: list[str] = []
        hypotheses: list[HypothesisItem] = []
        needs_verification: list[str] = []

        # 1. Knowledge QA Mode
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
            return {
                "executive_summary": det_summary,
                "deterministic_summary": det_summary,
                "observed_facts": observed_facts,
                "hypotheses": [],
                "needs_verification": needs_verification,
                "verified_root_cause": None,
            }

        # 2. Populate Observed Facts strictly from deterministic tool outputs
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
            }

        # 3. Anomaly & Breakdown Observations
        mix_bd = next(
            (b for b in breakdowns if b.simpsons_paradox_suspected or b.mix_shift_detected),
            None,
        )
        if report:
            for a in report.detected_anomalies:
                observed_facts.append(
                    f"[Observed Anomaly] {a.factual_summary} (change_start={a.change_start_date})"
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

        # 4. Build Ranked Hypotheses (strictly unverified)
        rank = 1
        if mix_bd is not None:
            top_seg = mix_bd.top_contributors[0].segment_value if mix_bd.top_contributors else "N/A"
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
                # If mix-shift explains CTR drop via Simpson's Paradox, lower creative fatigue priority
                conf = pc.confidence
                if mix_bd and mix_bd.simpsons_paradox_suspected and pc.funnel_stage == FunnelStage.creative:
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

        # Deduplicate needs_verification
        needs_verification = list(dict.fromkeys(needs_verification))
        if not needs_verification and report and report.detected_anomalies:
            needs_verification.append(
                "Check upstream ranking logs, creative frequency caps, and MMP/pixel attribution events before concluding root cause."
                if lang == "en"
                else "在得出最终业务根因前，需核对精排日志、创意频控记录及 MMP/Pixel 归因回传状态。"
            )

        # 5. Compose grounded deterministic executive summary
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
                f"{a.metric.upper()} ({a.pct_change:+.1%})" if a.pct_change is not None else a.metric.upper()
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

        # 6. Optional LLM synthesis (never computes metrics; subject to validator)
        if state.get("mode") == "llm" and self.llm.is_available:
            sys_prompt = (
                "You are AdPilot, a rigorous Advertising Diagnosis Assistant. "
                "Synthesize the EXACT deterministic facts provided without inventing numbers, "
                "never claim a verified root cause from observational data, and never guarantee ROI lifts. "
                f"Respond in {'Chinese' if lang == 'zh' else 'English'} as JSON matching the schema: "
                "{executive_summary: str, hypothesis_titles: list[str], hypothesis_explanations: list[str], additional_verification_checks: list[str]}."
            )
            usr_prompt = (
                f"User Query: {state['query']}\n"
                f"Observed Facts:\n" + "\n".join(f"- {f}" for f in observed_facts) + "\n"
                f"Candidate Hypotheses:\n" + "\n".join(f"- {h.title}: {h.explanation}" for h in hypotheses[:3])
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
                repair_notes.append(f"LLM synthesis failed ({err}); fell back to deterministic summary.")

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

    def _node_auto_research(self, state: AdPilotGraphState) -> dict:
        parsed = state["parsed_intent"]
        ms = state.get("metric_summary")
        report = state.get("anomaly_report")
        breakdowns = state.get("dimension_breakdowns", [])
        traces = list(state.get("tool_traces", []))

        if ms is None or report is None:
            return {"auto_research_plans": []}

        p_out, p_trace = self.tools.generate_experiment_plan(
            {
                "campaign_id": parsed.campaign_id,
                "anomaly_report": report.model_dump(),
                "metric_summary": ms.model_dump(),
                "breakdowns": [b.model_dump() for b in breakdowns],
                "language": parsed.language,
                "relative_mde": 0.10,
            },
            node_name="auto_research",
            step_order=len(traces) + 1,
        )
        traces.append(p_trace)
        return {"auto_research_plans": p_out.plans, "tool_traces": traces}

    def _node_evidence_validation(self, state: AdPilotGraphState) -> dict:
        parsed = state["parsed_intent"]
        rag = state.get("retrieval_result")
        elapsed_ms = round((time.perf_counter() - state["started_at"]) * 1000.0, 2)

        raw_report = DiagnosisReport(
            query=state["query"],
            language=parsed.language,
            mode=state.get("mode", "deterministic"),
            intent=parsed.intent,
            scope=state.get("scope", "ALL_CAMPAIGNS"),
            executive_summary=state.get("executive_summary", ""),
            observed_facts=state.get("observed_facts", []),
            metric_summary=state.get("metric_summary"),
            period_comparison=state.get("period_comparison"),
            anomaly_report=state.get("anomaly_report"),
            dimension_breakdowns=state.get("dimension_breakdowns", []),
            hypotheses=state.get("hypotheses", []),
            verified_root_cause=state.get("verified_root_cause"),
            needs_verification=state.get("needs_verification", []),
            knowledge_available=rag.has_sufficient_knowledge if rag else True,
            knowledge_abstention_reason=rag.abstention_reason if rag else None,
            citations=rag.citations if rag else [],
            auto_research_plans=state.get("auto_research_plans", []),
            tool_traces=state.get("tool_traces", []),
            data_quality_warnings=list(self.store.quality_summary.warnings),
            validation_passed=True,
            repair_applied=state.get("repair_applied", False),
            repair_notes=state.get("repair_notes", []),
            latency_ms=elapsed_ms,
        )

        validated = validate_and_repair_report(
            raw_report,
            deterministic_fallback_summary=state.get("deterministic_summary", ""),
        )
        return {"final_report": validated}
