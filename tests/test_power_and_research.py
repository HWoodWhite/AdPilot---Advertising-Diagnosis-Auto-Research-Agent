"""Tests for deterministic Power/MDE calculator and AutoResearchPlanner."""

from __future__ import annotations

from adpilot.anomaly.detector import AnomalyDetector
from adpilot.analytics.engine import AnalyticsEngine
from adpilot.config import get_settings
from adpilot.data.store import AdDataStore
from adpilot.research.planner import AutoResearchPlanner
from adpilot.research.power import estimate_proportion_sample_size


def test_power_sample_size_matches_statistical_formula() -> None:
    # Baseline p=0.02, relative_mde=0.10 -> p2=0.022, alpha=0.05, power=0.80
    # Exact two-proportion formula gives ceil(80,681.5) = 80,682 per arm
    est = estimate_proportion_sample_size(
        metric_name="CTR",
        baseline_rate=0.02,
        relative_mde=0.10,
        alpha=0.05,
        power=0.80,
        daily_traffic=50000,
        language="en",
    )
    assert est.required_sample_per_arm is not None
    assert 80000 <= est.required_sample_per_arm <= 81500
    assert est.required_total_sample == 2 * est.required_sample_per_arm
    assert est.estimated_days == 4
    assert est.feasible_within_28d is True


def test_low_traffic_flags_infeasible_within_28d() -> None:
    est = estimate_proportion_sample_size(
        metric_name="CVR",
        baseline_rate=0.03,
        relative_mde=0.10,
        daily_traffic=200,
        language="zh",
    )
    assert est.feasible_within_28d is False
    assert est.estimated_days is not None and est.estimated_days > 28
    assert "警告" in est.feasibility_note


def test_invalid_baseline_rate_handled_cleanly() -> None:
    est = estimate_proportion_sample_size(metric_name="CTR", baseline_rate=None)
    assert est.required_sample_per_arm is None
    assert est.feasible_within_28d is False


def test_auto_research_planner_includes_required_sections_and_disclaimer() -> None:
    store = AdDataStore.from_csv_path(get_settings().default_data_path, is_synthetic=True)
    df = store.query_filtered(campaign_id="CMP_003")
    ms = AnalyticsEngine.compute_metrics(df)
    anom = AnomalyDetector.detect(df, scope="CMP_003")
    plans = AutoResearchPlanner.generate_plans(
        anomaly_report=anom,
        metric_summary=ms,
        breakdowns=[],
        language="zh",
    )
    assert len(plans) >= 1
    p = plans[0]
    assert p.hypothesis
    assert len(p.evidence) >= 1
    assert p.experiment_design
    assert p.primary_metric
    assert len(p.guardrail_metrics) >= 2
    assert p.sample_size_estimate.required_sample_per_arm is not None
    assert p.expected_interpretation
    assert "不保证" in p.non_guarantee_disclaimer
