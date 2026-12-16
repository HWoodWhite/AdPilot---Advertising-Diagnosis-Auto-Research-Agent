"""Pydantic schemas for explainable anomaly detection and root-cause epistemic guards."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field


class AnomalyType(str, Enum):
    ctr_drop = "ctr_drop"
    cvr_drop = "cvr_drop"
    cpa_spike = "cpa_spike"
    roas_drop = "roas_drop"
    spend_spike = "spend_spike"
    impressions_drop = "impressions_drop"


class AnomalyStatus(str, Enum):
    anomaly_detected = "anomaly_detected"
    normal = "normal"
    insufficient_evidence = "insufficient_evidence"


class FunnelStage(str, Enum):
    recall = "recall"
    pre_ranking = "pre_ranking"
    ranking = "ranking"
    reranking_mixing = "reranking_mixing"
    bidding_pacing = "bidding_pacing"
    creative = "creative"
    post_click_lp = "post_click_lp"
    tracking_attribution = "tracking_attribution"
    traffic_mix_shift = "traffic_mix_shift"
    unknown = "unknown"


class ObservedAnomaly(BaseModel):
    """Statistical observation for one KPI; strictly distinct from verified root cause."""

    metric: str
    anomaly_type: AnomalyType
    status: AnomalyStatus
    baseline_value: Optional[float] = None
    current_value: Optional[float] = None
    abs_change: Optional[float] = None
    pct_change: Optional[float] = None
    rolling_mean: Optional[float] = None
    rolling_std: Optional[float] = None
    z_score: Optional[float] = None
    proportion_z_score: Optional[float] = None
    iqr_lower: Optional[float] = None
    iqr_upper: Optional[float] = None
    iqr_breach: bool = False
    modified_z_score: Optional[float] = None
    ewma_breach: bool = False
    ewma_value: Optional[float] = None
    cusum_breach: bool = False
    cusum_score: Optional[float] = None
    cusum_changepoint_date: Optional[str] = None
    seasonal_z_score: Optional[float] = None
    detection_methods_triggered: list[str] = Field(default_factory=list)
    sample_size_baseline: int = 0
    sample_size_current: int = 0
    baseline_days: int = 0
    current_days: int = 0
    change_start_date: Optional[str] = None
    insufficient_evidence_reason: Optional[str] = None
    factual_summary: str


class PossibleCause(BaseModel):
    """Unverified hypothesis mapped to an ad delivery funnel stage."""

    hypothesis: str
    funnel_stage: FunnelStage
    rationale: str
    confidence: Literal["high", "medium", "low"] = "medium"
    supporting_signals: list[str] = Field(default_factory=list)
    missing_checks: list[str] = Field(default_factory=list)


class AnomalyReport(BaseModel):
    """Full anomaly detection report with strict separation of observation vs root cause."""

    scope: str
    baseline_start: str
    baseline_end: str
    current_start: str
    current_end: str
    observations: list[ObservedAnomaly] = Field(default_factory=list)
    detected_anomalies: list[ObservedAnomaly] = Field(default_factory=list)
    insufficient_evidence_metrics: list[ObservedAnomaly] = Field(default_factory=list)
    normal_metrics: list[ObservedAnomaly] = Field(default_factory=list)
    possible_causes: list[PossibleCause] = Field(default_factory=list)
    verified_root_cause: Optional[str] = None
    verification_status: str = "unverified_observational_only"
