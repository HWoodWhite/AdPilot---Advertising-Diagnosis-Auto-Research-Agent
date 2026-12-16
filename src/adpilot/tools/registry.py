"""Pydantic-validated, read-only tool registry exposed to the AdPilot LangGraph agent."""

from __future__ import annotations

import time
from typing import Callable, Optional, TypeVar
from pydantic import BaseModel

from adpilot.analytics.breakdown import analyze_dimension_breakdown
from adpilot.analytics.engine import AnalyticsEngine
from adpilot.anomaly.detector import AnomalyDetector
from adpilot.data.store import AdDataStore
from adpilot.rag.retriever import AdKnowledgeRetriever
from adpilot.research.literature import LiteratureResearcher
from adpilot.research.planner import AutoResearchPlanner
from adpilot.schemas.report import ToolTraceEntry
from adpilot.schemas.tools import (
    AnalyzeDimensionBreakdownInput,
    AnalyzeDimensionBreakdownOutput,
    ComparePeriodsInput,
    ComparePeriodsOutput,
    DetectAnomaliesInput,
    DetectAnomaliesOutput,
    GenerateExperimentPlanInput,
    GenerateExperimentPlanOutput,
    QueryCampaignMetricsInput,
    QueryCampaignMetricsOutput,
    RetrieveAdKnowledgeInput,
    RetrieveAdKnowledgeOutput,
    SearchAdLiteratureInput,
    SearchAdLiteratureOutput,
)

TIn = TypeVar("TIn", bound=BaseModel)
TOut = TypeVar("TOut", bound=BaseModel)


class AdToolRegistry:
    """Strictly typed, read-only tool dispatcher with automatic execution tracing."""

    def __init__(
        self,
        store: AdDataStore,
        retriever: AdKnowledgeRetriever,
        literature: Optional[LiteratureResearcher] = None,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.literature = literature or LiteratureResearcher()

    def _run_validated(
        self,
        node_name: str,
        tool_name: str,
        step_order: int,
        raw_args: dict,
        input_model: type[TIn],
        output_model: type[TOut],
        fn: Callable[[TIn], TOut],
        summarizer: Callable[[TOut], str],
    ) -> tuple[TOut, ToolTraceEntry]:
        t0 = time.perf_counter()
        try:
            validated_in = input_model.model_validate(raw_args)
            result = fn(validated_in)
            validated_out = output_model.model_validate(result)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            trace = ToolTraceEntry(
                step_order=step_order,
                node_name=node_name,
                tool_name=tool_name,
                arguments=validated_in.model_dump(exclude_none=True),
                success=True,
                latency_ms=elapsed,
                summary=summarizer(validated_out),
            )
            return validated_out, trace
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            trace = ToolTraceEntry(
                step_order=step_order,
                node_name=node_name,
                tool_name=tool_name,
                arguments=raw_args,
                success=False,
                latency_ms=elapsed,
                summary=f"Tool validation/execution error: {exc}",
                error=str(exc),
            )
            raise ValueError(f"{tool_name} failed: {exc}") from exc

    def query_campaign_metrics(
        self,
        raw_args: dict,
        node_name: str = "metric_query",
        step_order: int = 1,
    ) -> tuple[QueryCampaignMetricsOutput, ToolTraceEntry]:
        def _exec(inp: QueryCampaignMetricsInput) -> QueryCampaignMetricsOutput:
            df = self.store.query_filtered(
                campaign_id=inp.campaign_id,
                ad_group_id=inp.ad_group_id,
                creative_id=inp.creative_id,
                country=inp.country,
                device=inp.device,
                date_start=inp.date_start,
                date_end=inp.date_end,
            )
            summary = AnalyticsEngine.compute_metrics(df)
            grouped = (
                AnalyticsEngine.aggregate_by_dimension(df, inp.group_by)
                if inp.group_by
                else []
            )
            scope = inp.campaign_id or "ALL_CAMPAIGNS"
            return QueryCampaignMetricsOutput(
                scope=scope, summary=summary, grouped_rows=grouped
            )

        return self._run_validated(
            node_name=node_name,
            tool_name="query_campaign_metrics",
            step_order=step_order,
            raw_args=raw_args,
            input_model=QueryCampaignMetricsInput,
            output_model=QueryCampaignMetricsOutput,
            fn=_exec,
            summarizer=lambda out: (
                f"Queried {out.scope}: {out.summary.impressions:,} impr, "
                f"{out.summary.clicks:,} clicks, {out.summary.conversions:,} conv, "
                f"spend={out.summary.spend:.2f}"
            ),
        )

    def compare_periods(
        self,
        raw_args: dict,
        node_name: str = "metric_query",
        step_order: int = 2,
    ) -> tuple[ComparePeriodsOutput, ToolTraceEntry]:
        def _exec(inp: ComparePeriodsInput) -> ComparePeriodsOutput:
            df = self.store.query_filtered(
                campaign_id=inp.campaign_id,
                country=inp.country,
                device=inp.device,
            )
            comp = AnalyticsEngine.compare_periods(
                df=df,
                baseline_start=inp.baseline_start,
                baseline_end=inp.baseline_end,
                current_start=inp.current_start,
                current_end=inp.current_end,
                scope_description=inp.campaign_id or "ALL_CAMPAIGNS",
            )
            return ComparePeriodsOutput(comparison=comp)

        return self._run_validated(
            node_name=node_name,
            tool_name="compare_periods",
            step_order=step_order,
            raw_args=raw_args,
            input_model=ComparePeriodsInput,
            output_model=ComparePeriodsOutput,
            fn=_exec,
            summarizer=lambda out: (
                f"Compared {out.comparison.baseline_start}..{out.comparison.baseline_end} vs "
                f"{out.comparison.current_start}..{out.comparison.current_end}"
            ),
        )

    def detect_anomalies(
        self,
        raw_args: dict,
        node_name: str = "anomaly_detection",
        step_order: int = 3,
    ) -> tuple[DetectAnomaliesOutput, ToolTraceEntry]:
        def _exec(inp: DetectAnomaliesInput) -> DetectAnomaliesOutput:
            df = self.store.query_filtered(
                campaign_id=inp.campaign_id,
                country=inp.country,
                device=inp.device,
            )
            report = AnomalyDetector.detect(
                df=df,
                scope=inp.campaign_id or "ALL_CAMPAIGNS",
                baseline_days=inp.baseline_days,
                current_days=inp.current_days,
                reference_end_date=inp.reference_end_date,
            )
            return DetectAnomaliesOutput(report=report)

        return self._run_validated(
            node_name=node_name,
            tool_name="detect_anomalies",
            step_order=step_order,
            raw_args=raw_args,
            input_model=DetectAnomaliesInput,
            output_model=DetectAnomaliesOutput,
            fn=_exec,
            summarizer=lambda out: (
                f"Detected {len(out.report.detected_anomalies)} anomaly(ies), "
                f"{len(out.report.insufficient_evidence_metrics)} insufficient-evidence metric(s)"
            ),
        )

    def analyze_dimension_breakdown(
        self,
        raw_args: dict,
        node_name: str = "dimension_breakdown",
        step_order: int = 4,
    ) -> tuple[AnalyzeDimensionBreakdownOutput, ToolTraceEntry]:
        def _exec(
            inp: AnalyzeDimensionBreakdownInput,
        ) -> AnalyzeDimensionBreakdownOutput:
            df = self.store.query_filtered(campaign_id=inp.campaign_id)
            bd = analyze_dimension_breakdown(
                df=df,
                dimension=inp.dimension,
                metric=inp.metric,
                baseline_start=inp.baseline_start,
                baseline_end=inp.baseline_end,
                current_start=inp.current_start,
                current_end=inp.current_end,
            )
            return AnalyzeDimensionBreakdownOutput(breakdown=bd)

        return self._run_validated(
            node_name=node_name,
            tool_name="analyze_dimension_breakdown",
            step_order=step_order,
            raw_args=raw_args,
            input_model=AnalyzeDimensionBreakdownInput,
            output_model=AnalyzeDimensionBreakdownOutput,
            fn=_exec,
            summarizer=lambda out: (
                f"Breakdown {out.breakdown.metric} by {out.breakdown.dimension}: "
                f"mix_shift={out.breakdown.mix_shift_detected}, simpson={out.breakdown.simpsons_paradox_suspected}"
            ),
        )

    def retrieve_ad_knowledge(
        self,
        raw_args: dict,
        node_name: str = "knowledge_retrieval",
        step_order: int = 5,
    ) -> tuple[RetrieveAdKnowledgeOutput, ToolTraceEntry]:
        def _exec(inp: RetrieveAdKnowledgeInput) -> RetrieveAdKnowledgeOutput:
            res = self.retriever.retrieve(query=inp.query, top_k=inp.top_k)
            return RetrieveAdKnowledgeOutput(retrieval=res)

        return self._run_validated(
            node_name=node_name,
            tool_name="retrieve_ad_knowledge",
            step_order=step_order,
            raw_args=raw_args,
            input_model=RetrieveAdKnowledgeInput,
            output_model=RetrieveAdKnowledgeOutput,
            fn=_exec,
            summarizer=lambda out: (
                f"RAG ({out.retrieval.retrieval_mode}): sufficient={out.retrieval.has_sufficient_knowledge}, "
                f"citations={len(out.retrieval.citations)}"
            ),
        )

    def generate_experiment_plan(
        self,
        raw_args: dict,
        node_name: str = "auto_research",
        step_order: int = 6,
    ) -> tuple[GenerateExperimentPlanOutput, ToolTraceEntry]:
        def _exec(
            inp: GenerateExperimentPlanInput,
        ) -> GenerateExperimentPlanOutput:
            plans = AutoResearchPlanner.generate_plans(
                anomaly_report=inp.anomaly_report,
                metric_summary=inp.metric_summary,
                breakdowns=inp.breakdowns,
                language=inp.language,
                relative_mde=inp.relative_mde,
            )
            return GenerateExperimentPlanOutput(plans=plans)

        return self._run_validated(
            node_name=node_name,
            tool_name="generate_experiment_plan",
            step_order=step_order,
            raw_args=raw_args,
            input_model=GenerateExperimentPlanInput,
            output_model=GenerateExperimentPlanOutput,
            fn=_exec,
            summarizer=lambda out: f"Generated {len(out.plans)} A/B experiment plan(s)",
        )

    def search_ad_literature(
        self,
        raw_args: dict,
        node_name: str = "researcher_agent",
        step_order: int = 7,
    ) -> tuple[SearchAdLiteratureOutput, ToolTraceEntry]:
        def _exec(inp: SearchAdLiteratureInput) -> SearchAdLiteratureOutput:
            res = self.literature.search(
                query=inp.query,
                funnel_stages=inp.funnel_stages,
                top_k=inp.top_k,
                enable_live_arxiv=inp.enable_live_arxiv,
                language=inp.language,
            )
            return SearchAdLiteratureOutput(result=res)

        return self._run_validated(
            node_name=node_name,
            tool_name="search_ad_literature",
            step_order=step_order,
            raw_args=raw_args,
            input_model=SearchAdLiteratureInput,
            output_model=SearchAdLiteratureOutput,
            fn=_exec,
            summarizer=lambda out: (
                f"Literature ({out.result.search_mode}): relevant={out.result.has_relevant_papers}, "
                f"papers={len(out.result.papers)}"
            ),
        )
