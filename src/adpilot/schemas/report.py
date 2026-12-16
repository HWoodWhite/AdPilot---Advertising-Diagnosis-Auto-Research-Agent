"""Pydantic schemas for Auto Research, experiment planning, and final DiagnosisReport."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

from adpilot.schemas.anomaly import AnomalyReport, FunnelStage
from adpilot.schemas.metrics import (
    DimensionBreakdownResult,
    MetricSummary,
    PeriodComparison,
)
from adpilot.schemas.rag import Citation, LiteraturePaper


class SampleSizeEstimate(BaseModel):
    """Deterministic statistical power / MDE sample size and duration estimate."""

    metric_name: str
    baseline_rate: Optional[float] = None
    relative_mde: float = 0.10
    absolute_mde: Optional[float] = None
    alpha: float = 0.05
    power: float = 0.80
    required_sample_per_arm: Optional[int] = None
    required_total_sample: Optional[int] = None
    daily_traffic_observed: Optional[float] = None
    estimated_days: Optional[int] = None
    feasible_within_28d: Optional[bool] = None
    feasibility_note: str


class ExperimentPlan(BaseModel):
    """Executable A/B experiment recommendation without unverified ROI promises."""

    title: str
    hypothesis: str
    funnel_stage: FunnelStage
    evidence: list[str] = Field(default_factory=list)
    experiment_design: str
    primary_metric: str
    guardrail_metrics: list[str] = Field(default_factory=list)
    sample_size_estimate: SampleSizeEstimate
    expected_interpretation: str
    rollback_criteria: str
    non_guarantee_disclaimer: str


class HypothesisItem(BaseModel):
    """Ranked diagnostic hypothesis with supporting and missing evidence."""

    priority_rank: int
    title: str
    funnel_stage: FunnelStage
    explanation: str
    confidence: Literal["high", "medium", "low"] = "medium"
    supporting_evidence: list[str] = Field(default_factory=list)
    needs_verification: list[str] = Field(default_factory=list)


class ToolTraceEntry(BaseModel):
    """Audit trace for one Pydantic-validated tool invocation."""

    step_order: int
    node_name: str
    tool_name: str
    arguments: dict
    success: bool
    latency_ms: float
    summary: str
    error: Optional[str] = None


class AgentMessage(BaseModel):
    """Structured handoff message between specialized agents in the LangGraph swarm."""

    step: int
    from_agent: str
    to_agent: str
    stage: str
    summary: str
    latency_ms: float = 0.0


class CriticReview(BaseModel):
    """Independent CriticAgent audit scorecard with bounded revision support."""

    approved: bool = True
    revision_round: int = 0
    issues_found: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    critique_summary: str = ""


class TraceSpan(BaseModel):
    """Structured execution span compatible with Langfuse ingestion and local JSONL logs."""

    span_id: str
    parent_span_id: Optional[str] = None
    name: str
    span_type: Literal["agent", "tool", "llm", "critic"] = "agent"
    agent_role: str
    status: Literal["ok", "error"] = "ok"
    started_at: str
    ended_at: str
    latency_ms: float
    input_summary: str = ""
    output_summary: str = ""
    metadata: dict = Field(default_factory=dict)


class DiagnosisReport(BaseModel):
    """Structured final output combining Multi-Agent Diagnosis & Auto Research."""

    query: str
    language: Literal["zh", "en"] = "zh"
    mode: Literal["deterministic", "llm"] = "deterministic"
    intent: Literal["diagnosis", "metric_query", "knowledge_qa", "research_request"]
    scope: str
    executive_summary: str
    observed_facts: list[str] = Field(default_factory=list)
    metric_summary: Optional[MetricSummary] = None
    period_comparison: Optional[PeriodComparison] = None
    anomaly_report: Optional[AnomalyReport] = None
    dimension_breakdowns: list[DimensionBreakdownResult] = Field(default_factory=list)
    hypotheses: list[HypothesisItem] = Field(default_factory=list)
    verified_root_cause: Optional[str] = None
    needs_verification: list[str] = Field(default_factory=list)
    knowledge_available: bool = True
    knowledge_abstention_reason: Optional[str] = None
    citations: list[Citation] = Field(default_factory=list)
    literature_references: list[LiteraturePaper] = Field(default_factory=list)
    auto_research_plans: list[ExperimentPlan] = Field(default_factory=list)
    tool_traces: list[ToolTraceEntry] = Field(default_factory=list)
    agent_messages: list[AgentMessage] = Field(default_factory=list)
    critic_review: Optional[CriticReview] = None
    trace_id: Optional[str] = None
    trace_spans: list[TraceSpan] = Field(default_factory=list)
    langfuse_exported: bool = False
    data_quality_warnings: list[str] = Field(default_factory=list)
    validation_passed: bool = True
    repair_applied: bool = False
    repair_notes: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
