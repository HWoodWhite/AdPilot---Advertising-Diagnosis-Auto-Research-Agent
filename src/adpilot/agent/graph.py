"""LangGraph StateGraph orchestrating 4-Agent collaboration + Critic revision + Langfuse tracing."""

from __future__ import annotations

import time
from typing import Literal, Optional
from langgraph.graph import END, StateGraph

from adpilot.agent.intent import parse_intent
from adpilot.agent.state import AdPilotGraphState
from adpilot.agent.validator import validate_and_repair_report
from adpilot.agents.analyst import AnalystAgent
from adpilot.agents.critic import CriticAgent
from adpilot.agents.experiment_designer import ExperimentDesignerAgent
from adpilot.agents.researcher import ResearcherAgent
from adpilot.config import Settings, get_settings
from adpilot.data.store import AdDataStore
from adpilot.llm.client import OpenAICompatibleClient
from adpilot.observability.tracer import ActiveTrace, AdPilotTracer
from adpilot.rag.retriever import AdKnowledgeRetriever
from adpilot.research.literature import LiteratureResearcher
from adpilot.schemas.report import AgentMessage, DiagnosisReport
from adpilot.tools.registry import AdToolRegistry


class AdPilotAgent:
    """Multi-Agent LangGraph workflow: SupervisorRouter -> Analyst -> Researcher -> ExperimentDesigner -> Critic."""

    def __init__(
        self,
        store: AdDataStore,
        retriever: Optional[AdKnowledgeRetriever] = None,
        settings: Optional[Settings] = None,
        literature: Optional[LiteratureResearcher] = None,
        tracer: Optional[AdPilotTracer] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store
        self.retriever = retriever or AdKnowledgeRetriever(settings=self.settings)
        self.literature = literature or LiteratureResearcher(settings=self.settings)
        self.tools = AdToolRegistry(
            store=self.store,
            retriever=self.retriever,
            literature=self.literature,
        )
        self.llm = OpenAICompatibleClient(settings=self.settings)
        self.tracer = tracer or AdPilotTracer(settings=self.settings)

        self.analyst = AnalystAgent(tools=self.tools)
        self.researcher = ResearcherAgent(tools=self.tools, llm=self.llm)
        self.experiment_designer = ExperimentDesignerAgent(tools=self.tools)
        self.critic = CriticAgent()

        # Thread-safe map of in-flight traces keyed by trace_id
        self._active_traces: dict[str, ActiveTrace] = {}
        self._graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AdPilotGraphState)

        graph.add_node("supervisor_router", self._node_supervisor_router)
        graph.add_node("analyst_metrics", self._node_analyst_metrics)
        graph.add_node("analyst_diagnosis", self._node_analyst_diagnosis)
        graph.add_node("researcher_agent", self._node_researcher)
        graph.add_node("experiment_designer_agent", self._node_experiment_designer)
        graph.add_node("critic_review", self._node_critic_review)
        graph.add_node("critic_revision", self._node_critic_revision)
        graph.add_node("finalize_and_trace", self._node_finalize_and_trace)

        graph.set_entry_point("supervisor_router")

        graph.add_conditional_edges(
            "supervisor_router",
            self._route_after_supervisor,
            {
                "knowledge_qa": "researcher_agent",
                "metric_query": "analyst_metrics",
                "diagnosis": "analyst_diagnosis",
            },
        )
        graph.add_edge("analyst_metrics", "researcher_agent")
        graph.add_edge("analyst_diagnosis", "researcher_agent")
        graph.add_conditional_edges(
            "researcher_agent",
            self._route_after_researcher,
            {
                "design_experiments": "experiment_designer_agent",
                "skip_experiments": "critic_review",
            },
        )
        graph.add_edge("experiment_designer_agent", "critic_review")
        graph.add_conditional_edges(
            "critic_review",
            self._route_after_critic,
            {
                "revise": "critic_revision",
                "approve": "finalize_and_trace",
            },
        )
        graph.add_edge("critic_revision", "critic_review")
        graph.add_edge("finalize_and_trace", END)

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
        enable_live_arxiv: Optional[bool] = None,
        session_id: Optional[str] = None,
    ) -> DiagnosisReport:
        resolved_mode: Literal["deterministic", "llm"] = mode or (
            "llm" if self.llm.is_available else "deterministic"
        )
        live_arxiv = (
            self.settings.enable_live_arxiv
            if enable_live_arxiv is None
            else enable_live_arxiv
        )
        active_trace = self.tracer.start_trace(
            query=query, mode=resolved_mode, session_id=session_id
        )
        self._active_traces[active_trace.trace_id] = active_trace

        initial_state: AdPilotGraphState = {
            "query": query,
            "mode": resolved_mode,
            "override_campaign_id": campaign_id,
            "override_country": country,
            "override_device": device,
            "override_date_start": date_start,
            "override_date_end": date_end,
            "enable_live_arxiv": live_arxiv,
            "session_id": active_trace.session_id,
            "trace_id": active_trace.trace_id,
            "started_at": time.perf_counter(),
            "tool_traces": [],
            "agent_messages": [],
            "dimension_breakdowns": [],
            "observed_facts": [],
            "hypotheses": [],
            "needs_verification": [],
            "auto_research_plans": [],
            "data_quality_warnings": list(self.store.quality_summary.warnings),
            "revision_round": 0,
            "repair_applied": False,
            "repair_notes": [],
        }
        try:
            out_state = self._graph.invoke(initial_state)
            return out_state["final_report"]
        finally:
            self._active_traces.pop(active_trace.trace_id, None)

    def _get_trace(self, state: AdPilotGraphState) -> ActiveTrace:
        return self._active_traces[state["trace_id"]]

    # ---- Routing Decisions ----
    @staticmethod
    def _route_after_supervisor(state: AdPilotGraphState) -> str:
        intent = state["parsed_intent"].intent
        if intent == "knowledge_qa":
            return "knowledge_qa"
        if intent == "metric_query":
            return "metric_query"
        return "diagnosis"

    @staticmethod
    def _route_after_researcher(state: AdPilotGraphState) -> str:
        intent = state["parsed_intent"].intent
        if intent in {"knowledge_qa", "metric_query"}:
            return "skip_experiments"
        anom = state.get("anomaly_report")
        if anom is None:
            return "skip_experiments"
        if (
            intent == "research_request"
            or len(anom.detected_anomalies) > 0
            or len(anom.insufficient_evidence_metrics) >= 4
        ):
            return "design_experiments"
        return "skip_experiments"

    @staticmethod
    def _route_after_critic(state: AdPilotGraphState) -> str:
        review = state.get("critic_review")
        rev_round = int(state.get("revision_round", 0))
        if review is not None and not review.approved and rev_round < 1:
            return "revise"
        return "approve"

    # ---- Graph Nodes ----
    def _node_supervisor_router(self, state: AdPilotGraphState) -> dict:
        trace = self._get_trace(state)
        t0 = time.perf_counter()
        with trace.span(
            name="supervisor_intent_routing",
            span_type="agent",
            agent_role="SupervisorRouter",
            input_summary=state["query"],
        ) as sp:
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
            sp["output_summary"] = (
                f"intent={parsed.intent}, lang={parsed.language}, scope={scope}"
            )

        target = (
            "ResearcherAgent" if parsed.intent == "knowledge_qa" else "AnalystAgent"
        )
        msg = AgentMessage(
            step=1,
            from_agent="SupervisorRouter",
            to_agent=target,
            stage="routing",
            summary=f"Routed query ({parsed.language}, intent={parsed.intent}) to {target} [scope={scope}]",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        return {
            "parsed_intent": parsed,
            "scope": scope,
            "agent_messages": [msg],
        }

    def _node_analyst_metrics(self, state: AdPilotGraphState) -> dict:
        return self.analyst.run_metrics(state, self._get_trace(state))

    def _node_analyst_diagnosis(self, state: AdPilotGraphState) -> dict:
        return self.analyst.run_diagnosis_analysis(state, self._get_trace(state))

    def _node_researcher(self, state: AdPilotGraphState) -> dict:
        return self.researcher.run(state, self._get_trace(state))

    def _node_experiment_designer(self, state: AdPilotGraphState) -> dict:
        return self.experiment_designer.run(state, self._get_trace(state))

    def _node_critic_review(self, state: AdPilotGraphState) -> dict:
        return self.critic.review(state, self._get_trace(state))

    def _node_critic_revision(self, state: AdPilotGraphState) -> dict:
        return self.critic.revise(state, self._get_trace(state))

    def _node_finalize_and_trace(self, state: AdPilotGraphState) -> dict:
        trace = self._get_trace(state)
        parsed = state["parsed_intent"]
        rag = state.get("retrieval_result")
        lit = state.get("literature_result")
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
            literature_references=lit.papers if lit else [],
            auto_research_plans=state.get("auto_research_plans", []),
            tool_traces=state.get("tool_traces", []),
            agent_messages=state.get("agent_messages", []),
            critic_review=state.get("critic_review"),
            trace_id=trace.trace_id,
            trace_spans=list(trace.spans),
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

        exported, _ = self.tracer.finalize_and_export(
            trace=trace,
            output_summary=validated.executive_summary,
            metadata={
                "intent": validated.intent,
                "scope": validated.scope,
                "language": validated.language,
                "tool_calls": len(validated.tool_traces),
                "anomalies": (
                    len(validated.anomaly_report.detected_anomalies)
                    if validated.anomaly_report
                    else 0
                ),
            },
        )
        final_report = validated.model_copy(
            update={
                "langfuse_exported": exported,
                "trace_spans": list(trace.spans),
            }
        )
        return {"final_report": final_report}
