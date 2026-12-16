"""Tests for P2 advanced anomaly detectors: MAD Modified Z, EWMA, CUSUM changepoint, and Seasonal Z."""

from __future__ import annotations

from datetime import date, timedelta
import numpy as np
import pandas as pd

from adpilot.anomaly.detector import AnomalyDetector
from adpilot.schemas.anomaly import AnomalyStatus, AnomalyType


def test_gradual_ctr_drift_caught_by_cusum_and_ewma() -> None:
    rng = np.random.default_rng(7)
    d0 = date(2026, 9, 1)
    rows = []
    # 28 days stable baseline around CTR=0.030 (±0.0007 natural variation)
    for i in range(28):
        ctr = 0.030 + float(rng.normal(0.0, 0.0007))
        rows.append(
            {
                "date": (d0 + timedelta(days=i)).isoformat(),
                "campaign_id": "DRIFT_CMP",
                "campaign_name": "Gradual_Drift",
                "ad_group_id": "AG1",
                "creative_id": "CR1",
                "country": "US",
                "device": "iOS",
                "impressions": 10000,
                "clicks": int(round(10000 * ctr)),
                "conversions": 25,
                "spend": 100.0,
                "revenue": 300.0,
            }
        )
    # 10 days gradual downward drift (-11% blended drop, milder than abrupt -15% rule)
    for j in range(10):
        ctr = 0.0288 - 0.00048 * j
        rows.append(
            {
                "date": (d0 + timedelta(days=28 + j)).isoformat(),
                "campaign_id": "DRIFT_CMP",
                "campaign_name": "Gradual_Drift",
                "ad_group_id": "AG1",
                "creative_id": "CR1",
                "country": "US",
                "device": "iOS",
                "impressions": 10000,
                "clicks": int(round(10000 * ctr)),
                "conversions": 25,
                "spend": 100.0,
                "revenue": 300.0,
            }
        )
    rep = AnomalyDetector.detect(pd.DataFrame(rows), scope="DRIFT_CMP", baseline_days=28, current_days=10)
    ctr_obs = next(o for o in rep.observations if o.metric == "ctr")
    assert ctr_obs.status == AnomalyStatus.anomaly_detected
    assert ctr_obs.cusum_breach is True
    assert ctr_obs.ewma_breach is True
    assert ctr_obs.cusum_changepoint_date is not None
    assert "cusum" in ctr_obs.detection_methods_triggered
    assert "ewma" in ctr_obs.detection_methods_triggered


def test_robust_mad_catches_shift_despite_baseline_outlier() -> None:
    d0 = date(2026, 9, 1)
    rows = []
    for i in range(21):
        # Day 5 has a huge 1-day outlier spike inflating standard deviation!
        ctr = 0.14 if i == 5 else (0.025 + (0.0005 if i % 2 == 0 else -0.0005))
        rows.append(
            {
                "date": (d0 + timedelta(days=i)).isoformat(),
                "campaign_id": "OUTLIER_BASE",
                "campaign_name": "Outlier_Baseline",
                "ad_group_id": "AG1",
                "creative_id": "CR1",
                "country": "US",
                "device": "iOS",
                "impressions": 10000,
                "clicks": int(round(10000 * ctr)),
                "conversions": 25,
                "spend": 100.0,
                "revenue": 300.0,
            }
        )
    for j in range(5):
        rows.append(
            {
                "date": (d0 + timedelta(days=21 + j)).isoformat(),
                "campaign_id": "OUTLIER_BASE",
                "campaign_name": "Outlier_Baseline",
                "ad_group_id": "AG1",
                "creative_id": "CR1",
                "country": "US",
                "device": "iOS",
                "impressions": 10000,
                "clicks": 175,
                "conversions": 18,
                "spend": 100.0,
                "revenue": 250.0,
            }
        )
    rep = AnomalyDetector.detect(pd.DataFrame(rows), scope="OUTLIER_BASE", baseline_days=21, current_days=5)
    ctr_obs = next(o for o in rep.observations if o.metric == "ctr")
    # Classic z-score is diluted by outlier spike (|z| < 2), while Robust MAD Modified Z detects it cleanly
    assert ctr_obs.z_score is not None and abs(ctr_obs.z_score) < 2.0
    assert ctr_obs.modified_z_score is not None and ctr_obs.modified_z_score <= -2.5
    assert ctr_obs.status == AnomalyStatus.anomaly_detected
    assert "mad_modified_z" in ctr_obs.detection_methods_triggered


def test_strong_weekend_seasonality_suppresses_false_positive() -> None:
    # Start Monday 2026-09-07 -> 28 full days (4 weeks) ending Sunday 2026-10-04
    # Then evaluate 2-day weekend Sat-Sun 2026-10-03..2026-10-04 against prior 26 days!
    d0 = date(2026, 9, 7)
    rows = []
    for i in range(28):
        cur_d = d0 + timedelta(days=i)
        is_wknd = cur_d.weekday() >= 5
        ctr = 0.019 if is_wknd else 0.026
        rows.append(
            {
                "date": cur_d.isoformat(),
                "campaign_id": "SEASONAL",
                "campaign_name": "Seasonal_Pattern",
                "ad_group_id": "AG1",
                "creative_id": "CR1",
                "country": "US",
                "device": "iOS",
                "impressions": 10000,
                "clicks": int(round(10000 * ctr)),
                "conversions": 20,
                "spend": 100.0,
                "revenue": 280.0,
            }
        )
    # Current window = Sat-Sun (both weekend days -> ~19% below overall avg, yet 0% shift vs normal weekends!)
    rep = AnomalyDetector.detect(pd.DataFrame(rows), scope="SEASONAL", baseline_days=26, current_days=2)
    ctr_obs = next(o for o in rep.observations if o.metric == "ctr")
    assert ctr_obs.seasonal_z_score is not None and abs(ctr_obs.seasonal_z_score) < 1.8
    assert ctr_obs.status == AnomalyStatus.normal
    assert AnomalyType.ctr_drop not in {a.anomaly_type for a in rep.detected_anomalies}
