"""Strict Pydantic input and output schemas for all AdPilot agent tools."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

from adpilot.schemas.anomaly import AnomalyReport
from adpilot.schemas.metrics import (
    DimensionBreakdownResult,
    DimensionMetricRow,
    MetricSummary,
    PeriodComparison,
)
from adpilot.schemas.rag import LiteratureSearchResult, RetrievalResult
from adpilot.schemas.report import ExperimentPlan


class QueryCampaignMetricsInput(BaseModel):
    campaign_id: Optional[str] = None
    ad_group_id: Optional[str] = None
    creative_id: Optional[str] = None
    country: Optional[str] = None
    device: Optional[str] = None
    date_start: Optional[str] = None
    date_end: Optional[str] = None
    group_by: list[
        Literal[
            "campaign_id",
            "campaign_name",
            "ad_group_id",
            "creative_id",
            "country",
            "device",
            "date",
        ]
    ] = Field(default_factory=list)


class QueryCampaignMetricsOutput(BaseModel):
    scope: str
    summary: MetricSummary
    grouped_rows: list[DimensionMetricRow] = Field(default_factory=list)


class ComparePeriodsInput(BaseModel):
    campaign_id: Optional[str] = None
    country: Optional[str] = None
    device: Optional[str] = None
    baseline_start: str
    baseline_end: str
    current_start: str
    current_end: str

    @model_validator(mode="after")
    def validate_date_order(self) -> "ComparePeriodsInput":
        if self.baseline_start > self.baseline_end:
            raise ValueError("baseline_start must be <= baseline_end")
        if self.current_start > self.current_end:
            raise ValueError("current_start must be <= current_end")
        return self


class ComparePeriodsOutput(BaseModel):
    comparison: PeriodComparison


class DetectAnomaliesInput(BaseModel):
    campaign_id: Optional[str] = None
    country: Optional[str] = None
    device: Optional[str] = None
    baseline_days: int = Field(default=30, ge=3, le=180)
    current_days: int = Field(default=7, ge=1, le=60)
    reference_end_date: Optional[str] = None


class DetectAnomaliesOutput(BaseModel):
    report: AnomalyReport


class AnalyzeDimensionBreakdownInput(BaseModel):
    campaign_id: Optional[str] = None
    dimension: Literal["country", "device", "creative_id", "ad_group_id"]
    metric: Literal["ctr", "cvr", "cpa", "roas", "impressions", "spend"] = "ctr"
    baseline_start: str
    baseline_end: str
    current_start: str
    current_end: str


class AnalyzeDimensionBreakdownOutput(BaseModel):
    breakdown: DimensionBreakdownResult


class RetrieveAdKnowledgeInput(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=4, ge=1, le=10)


class RetrieveAdKnowledgeOutput(BaseModel):
    retrieval: RetrievalResult


class SearchAdLiteratureInput(BaseModel):
    query: str = Field(..., min_length=2)
    funnel_stages: list[str] = Field(default_factory=list)
    top_k: int = Field(default=3, ge=1, le=8)
    enable_live_arxiv: bool = False
    language: Literal["zh", "en"] = "zh"


class SearchAdLiteratureOutput(BaseModel):
    result: LiteratureSearchResult


class GenerateExperimentPlanInput(BaseModel):
    campaign_id: Optional[str] = None
    anomaly_report: AnomalyReport
    metric_summary: MetricSummary
    breakdowns: list[DimensionBreakdownResult] = Field(default_factory=list)
    language: Literal["zh", "en"] = "zh"
    relative_mde: float = Field(default=0.10, gt=0.0, lt=1.0)


class GenerateExperimentPlanOutput(BaseModel):
    plans: list[ExperimentPlan] = Field(default_factory=list)
