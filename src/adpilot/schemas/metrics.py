"""Pydantic schemas for advertising analytics metrics and breakdowns."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

REQUIRED_COLUMNS: list[str] = [
    "date",
    "campaign_id",
    "campaign_name",
    "ad_group_id",
    "creative_id",
    "country",
    "device",
    "impressions",
    "clicks",
    "conversions",
    "spend",
    "revenue",
]

OPTIONAL_DIAGNOSTIC_COLUMNS: list[str] = [
    "bid_strategy",
    "avg_bid",
    "target_cpa",
    "frequency",
    "landing_page_views",
    "auction_win_rate",
]

ALLOWED_DIMENSIONS: list[str] = [
    "campaign_id",
    "campaign_name",
    "ad_group_id",
    "creative_id",
    "country",
    "device",
    "date",
]


class DataQualitySummary(BaseModel):
    """Summary of CSV ingestion, coercion, and data-quality warnings."""

    source_name: str
    is_synthetic: bool = True
    total_rows: int
    valid_rows: int
    dropped_rows: int = 0
    warnings: list[str] = Field(default_factory=list)
    available_optional_columns: list[str] = Field(default_factory=list)
    has_optional_diagnostics: bool = False
    date_min: Optional[str] = None
    date_max: Optional[str] = None
    campaigns: list[str] = Field(default_factory=list)


class MetricSummary(BaseModel):
    """Deterministic advertising KPI summary. Division-by-zero yields None."""

    impressions: int = 0
    clicks: int = 0
    conversions: int = 0
    spend: float = 0.0
    revenue: float = 0.0
    ctr: Optional[float] = None
    cvr: Optional[float] = None
    cpc: Optional[float] = None
    cpm: Optional[float] = None
    cpa: Optional[float] = None
    roas: Optional[float] = None

    # Optional diagnostic signals (None if unavailable or zero denominator)
    lp_view_rate: Optional[float] = None
    avg_frequency: Optional[float] = None
    avg_bid: Optional[float] = None
    target_cpa: Optional[float] = None
    avg_win_rate: Optional[float] = None
    dominant_bid_strategy: Optional[str] = None
    available_optional_columns: list[str] = Field(default_factory=list)

    row_count: int = 0
    date_start: Optional[str] = None
    date_end: Optional[str] = None


class DimensionMetricRow(BaseModel):
    """Metrics aggregated by one or more analytical dimensions."""

    dimensions: dict[str, str]
    metrics: MetricSummary


class PeriodComparison(BaseModel):
    """Deterministic comparison between a baseline period and current period."""

    scope_description: str
    baseline_start: str
    baseline_end: str
    current_start: str
    current_end: str
    baseline_days: int
    current_days: int
    baseline: MetricSummary
    current: MetricSummary
    abs_deltas: dict[str, Optional[float]] = Field(default_factory=dict)
    pct_deltas: dict[str, Optional[float]] = Field(default_factory=dict)


class SegmentContribution(BaseModel):
    """Contribution of one dimension segment to an overall metric change."""

    segment_value: str
    baseline_weight: float
    current_weight: float
    weight_delta: float
    baseline_metric: Optional[float] = None
    current_metric: Optional[float] = None
    metric_pct_change: Optional[float] = None
    rate_contribution: float = 0.0
    mix_contribution: float = 0.0
    total_impact: float = 0.0
    baseline_numerator: float = 0.0
    baseline_denominator: float = 0.0
    current_numerator: float = 0.0
    current_denominator: float = 0.0


class DimensionBreakdownResult(BaseModel):
    """Kitagawa rate-vs-mix decomposition & contributor ranking for a dimension."""

    dimension: Literal["country", "device", "creative_id", "ad_group_id"]
    metric: Literal["ctr", "cvr", "cpa", "roas", "impressions", "spend"]
    baseline_overall: Optional[float] = None
    current_overall: Optional[float] = None
    total_change: Optional[float] = None
    rate_effect: Optional[float] = None
    mix_effect: Optional[float] = None
    mix_share_of_change: Optional[float] = None
    mix_shift_detected: bool = False
    simpsons_paradox_suspected: bool = False
    top_contributors: list[SegmentContribution] = Field(default_factory=list)
    summary_note: str = ""
