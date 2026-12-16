"""Tests for AnomalyDetector covering all 6 rules, edge cases, and epistemic rules."""

from __future__ import annotations

import pandas as pd
import pytest

from adpilot.anomaly.detector import AnomalyDetector
from adpilot.config import get_settings
from adpilot.data.store import AdDataStore
from adpilot.schemas.anomaly import AnomalyStatus, AnomalyType


@pytest.fixture(scope="module")
def sample_store() -> AdDataStore:
    return AdDataStore.from_csv_path(get_settings().default_data_path, is_synthetic=True)


def test_normal_campaign_has_zero_false_positives(sample_store: AdDataStore) -> None:
    df = sample_store.query_filtered(campaign_id="CMP_001")
    rep = AnomalyDetector.detect(df, scope="CMP_001")
    assert rep.detected_anomalies == []
    assert len(rep.normal_metrics) == 6
    assert rep.verified_root_cause is None
    assert rep.verification_status == "unverified_observational_only"


def test_ctr_drop_detected_on_creative_fatigue(sample_store: AdDataStore) -> None:
    df = sample_store.query_filtered(campaign_id="CMP_002")
    rep = AnomalyDetector.detect(df, scope="CMP_002")
    types = {a.anomaly_type for a in rep.detected_anomalies}
    assert AnomalyType.ctr_drop in types
    assert AnomalyType.cvr_drop not in types
    ctr_obs = next(a for a in rep.detected_anomalies if a.anomaly_type == AnomalyType.ctr_drop)
    assert ctr_obs.pct_change is not None and ctr_obs.pct_change <= -0.15
    assert ctr_obs.rolling_mean is not None
    assert ctr_obs.iqr_lower is not None
    assert ctr_obs.change_start_date is not None
    assert rep.verified_root_cause is None


def test_cvr_drop_cpa_spike_roas_drop_detected(sample_store: AdDataStore) -> None:
    df = sample_store.query_filtered(campaign_id="CMP_003")
    rep = AnomalyDetector.detect(df, scope="CMP_003")
    types = {a.anomaly_type for a in rep.detected_anomalies}
    assert {AnomalyType.cvr_drop, AnomalyType.cpa_spike, AnomalyType.roas_drop}.issubset(types)
    assert rep.verified_root_cause is None


def test_spend_spike_cpa_spike_roas_drop_detected(sample_store: AdDataStore) -> None:
    df = sample_store.query_filtered(campaign_id="CMP_004")
    rep = AnomalyDetector.detect(df, scope="CMP_004")
    types = {a.anomaly_type for a in rep.detected_anomalies}
    assert {AnomalyType.spend_spike, AnomalyType.cpa_spike, AnomalyType.roas_drop}.issubset(types)


def test_impressions_drop_detected(sample_store: AdDataStore) -> None:
    df = sample_store.query_filtered(campaign_id="CMP_005")
    rep = AnomalyDetector.detect(df, scope="CMP_005")
    types = {a.anomaly_type for a in rep.detected_anomalies}
    assert AnomalyType.impressions_drop in types


def test_small_sample_returns_insufficient_evidence(sample_store: AdDataStore) -> None:
    df = sample_store.query_filtered(campaign_id="CMP_007")
    rep = AnomalyDetector.detect(df, scope="CMP_007")
    assert rep.detected_anomalies == []
    assert len(rep.insufficient_evidence_metrics) == 6
    assert all(
        "Insufficient Evidence" in (m.insufficient_evidence_reason or "")
        for m in rep.insufficient_evidence_metrics
    )


def test_zero_std_baseline_does_not_crash() -> None:
    # Constant baseline CTR=0.05 (std=0), sudden drop to 0.01 in current 3 days
    rows = []
    for i in range(10):
        rows.append(
            {
                "date": f"2026-10-{i+1:02d}",
                "campaign_id": "CONST",
                "campaign_name": "Const",
                "ad_group_id": "AG",
                "creative_id": "CR",
                "country": "US",
                "device": "iOS",
                "impressions": 2000,
                "clicks": 100,
                "conversions": 10,
                "spend": 100.0,
                "revenue": 250.0,
            }
        )
    for i in range(10, 13):
        rows.append(
            {
                "date": f"2026-10-{i+1:02d}",
                "campaign_id": "CONST",
                "campaign_name": "Const",
                "ad_group_id": "AG",
                "creative_id": "CR",
                "country": "US",
                "device": "iOS",
                "impressions": 2000,
                "clicks": 20,
                "conversions": 2,
                "spend": 100.0,
                "revenue": 50.0,
            }
        )
    df = pd.DataFrame(rows)
    rep = AnomalyDetector.detect(df, scope="CONST", baseline_days=10, current_days=3)
    ctr_obs = next(o for o in rep.observations if o.metric == "ctr")
    assert ctr_obs.z_score is None
    assert ctr_obs.status == AnomalyStatus.anomaly_detected
