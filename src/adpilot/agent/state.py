"""LangGraph State definition for AdPilot dual-role workflow."""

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
from adpilot.schemas.rag import RetrievalResult
from adpilot.schemas.report import (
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
    started_at: float

    # Parsed Intent
    parsed_intent: ParsedIntent

    # Tool Outputs (Diagnosis Role)
    scope: str
    metric_summary: Optional[MetricSummary]
    grouped_rows: list[DimensionMetricRow]
    period_comparison: Optional[PeriodComparison]
    anomaly_report: Optional[AnomalyReport]
    dimension_breakdowns: list[DimensionBreakdownResult]
    retrieval_result: Optional[RetrievalResult]

    # Synthesis & Validation
    executive_summary: str
    deterministic_summary: str
    observed_facts: list[str]
    hypotheses: list[HypothesisItem]
    needs_verification: list[str]
    verified_root_cause: Optional[str]
    repair_applied: bool
    repair_notes: list[str]

    # Auto Research Role
    auto_research_plans: list[ExperimentPlan]

    # Tracing & Final Report
    tool_traces: list[ToolTraceEntry]
    final_report: DiagnosisReport
