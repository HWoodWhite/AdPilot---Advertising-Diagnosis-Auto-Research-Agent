"""LangGraph State definition for AdPilot Multi-Agent collaborative workflow."""

from __future__ import annotations

from typing import Literal, Optional, TypedDict

from adpilot.agent.intent import ParsedIntent
from adpilot.schemas.anomaly import AnomalyReport
from adpilot.schemas.metrics import (
    DimensionBreakdownResult,
    DimensionMetricRow,
    MetricSummary,
    PeriodComparison,
)
from adpilot.schemas.rag import LiteratureSearchResult, RetrievalResult
from adpilot.schemas.report import (
    AgentMessage,
    CriticReview,
    DiagnosisReport,
    ExperimentPlan,
    HypothesisItem,
    ToolTraceEntry,
)


class AdPilotGraphState(TypedDict, total=False):
    # Input & Overrides
    query: str
    mode: Literal["deterministic", "llm"]
    override_campaign_id: Optional[str]
    override_country: Optional[str]
    override_device: Optional[str]
    override_date_start: Optional[str]
    override_date_end: Optional[str]
    enable_live_arxiv: bool
    session_id: Optional[str]
    trace_id: str
    started_at: float

    # Parsed Intent
    parsed_intent: ParsedIntent

    # AnalystAgent Outputs
    scope: str
    metric_summary: Optional[MetricSummary]
    grouped_rows: list[DimensionMetricRow]
    period_comparison: Optional[PeriodComparison]
    anomaly_report: Optional[AnomalyReport]
    dimension_breakdowns: list[DimensionBreakdownResult]
    data_quality_warnings: list[str]

    # ResearcherAgent Outputs
    retrieval_result: Optional[RetrievalResult]
    literature_result: Optional[LiteratureSearchResult]
    executive_summary: str
    deterministic_summary: str
    observed_facts: list[str]
    hypotheses: list[HypothesisItem]
    needs_verification: list[str]
    verified_root_cause: Optional[str]
    repair_applied: bool
    repair_notes: list[str]

    # ExperimentDesignerAgent Outputs
    auto_research_plans: list[ExperimentPlan]

    # CriticAgent & Multi-Agent Collaboration
    agent_messages: list[AgentMessage]
    critic_review: Optional[CriticReview]
    revision_round: int

    # Tracing & Final Report
    tool_traces: list[ToolTraceEntry]
    final_report: DiagnosisReport
