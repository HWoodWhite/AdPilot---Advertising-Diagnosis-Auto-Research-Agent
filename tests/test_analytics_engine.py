"""Tests for AnalyticsEngine, AdDataStore sanitization, and Kitagawa Mix-Shift decomposition."""

from __future__ import annotations

import math
import pandas as pd
import pytest

from adpilot.analytics.breakdown import analyze_dimension_breakdown
from adpilot.analytics.engine import AnalyticsEngine
from adpilot.config import get_settings
from adpilot.data.store import AdDataStore
from adpilot.schemas.metrics import REQUIRED_COLUMNS


def test_exact_kpi_formulas() -> None:
    df = pd.DataFrame(
        [
            {
                "date": "2026-10-01",
                "campaign_id": "C1",
                "campaign_name": "Camp1",
                "ad_group_id": "AG1",
                "creative_id": "CR1",
                "country": "US",
                "device": "iOS",
                "impressions": 10000,
                "clicks": 250,
                "conversions": 25,
                "spend": 200.0,
                "revenue": 600.0,
            }
        ]
    )
    store = AdDataStore(df, source_name="unit_test")
    m = AnalyticsEngine.compute_metrics(store.query_filtered())

    assert m.impressions == 10000
    assert m.clicks == 250
    assert m.conversions == 25
    assert m.spend == pytest.approx(200.0)
    assert m.revenue == pytest.approx(600.0)
    assert m.ctr == pytest.approx(250 / 10000)
    assert m.cvr == pytest.approx(25 / 250)
    assert m.cpc == pytest.approx(200.0 / 250)
    assert m.cpm == pytest.approx(200.0 / 10000 * 1000)
    assert m.cpa == pytest.approx(200.0 / 25)
    assert m.roas == pytest.approx(600.0 / 200.0)
    assert m.available_optional_columns == []
    assert m.lp_view_rate is None


def test_zero_denominators_yield_none_without_nan_or_inf() -> None:
    cfg = get_settings()
    store = AdDataStore.from_csv_path(cfg.edge_data_path, is_synthetic=True)
    # Row with 0 impressions, 0 clicks, 0 conversions, 0 spend
    df_zero = store.query_filtered(campaign_id="EDGE_ZERO", date_start="2026-10-01", date_end="2026-10-01")
    m0 = AnalyticsEngine.compute_metrics(df_zero)
    assert m0.ctr is None
    assert m0.cvr is None
    assert m0.cpc is None
    assert m0.cpm is None
    assert m0.cpa is None
    assert m0.roas is None

    # Row with clicks=0, impressions=500, spend=12.5, conversions=0
    df_no_click = store.query_filtered(campaign_id="EDGE_ZERO", date_start="2026-10-02", date_end="2026-10-02")
    m1 = AnalyticsEngine.compute_metrics(df_no_click)
    assert m1.ctr == pytest.approx(0.0)
    assert m1.cpm == pytest.approx(25.0)
    assert m1.cvr is None
    assert m1.cpc is None
    assert m1.cpa is None
    assert m1.roas == pytest.approx(0.0)


def test_dirty_csv_sanitization_and_warnings() -> None:
    cfg = get_settings()
    store = AdDataStore.from_csv_path(cfg.edge_data_path, is_synthetic=True)
    qs = store.quality_summary
    # One negative row (2026-10-06) should be quarantined
    assert qs.total_rows == 6
    assert qs.dropped_rows == 1
    assert qs.valid_rows == 5
    assert any("negative" in w.lower() for w in qs.warnings)
    assert any("clicks > impressions" in w.lower() for w in qs.warnings)
    assert any("unknown" in w.lower() for w in qs.warnings)


def test_missing_required_columns_raises_value_error() -> None:
    bad_df = pd.DataFrame([{"date": "2026-10-01", "campaign_id": "C1"}])
    with pytest.raises(ValueError, match="missing required columns"):
        AdDataStore(bad_df)


def test_all_six_dimensions_and_date_filtering() -> None:
    cfg = get_settings()
    store = AdDataStore.from_csv_path(cfg.default_data_path, is_synthetic=True)
    df = store.query_filtered(campaign_id="CMP_001", date_start="2026-10-01", date_end="2026-10-05")
    assert df["date"].nunique() == 5

    for dim in ["campaign_id", "ad_group_id", "creative_id", "country", "device", "date"]:
        rows = AnalyticsEngine.aggregate_by_dimension(df, [dim])
        assert len(rows) > 0
        total_imp = sum(r.metrics.impressions for r in rows)
        assert total_imp == int(df["impressions"].sum())


def test_kitagawa_mix_shift_and_simpsons_paradox_exact_identity() -> None:
    cfg = get_settings()
    store = AdDataStore.from_csv_path(cfg.default_data_path, is_synthetic=True)
    df = store.query_filtered(campaign_id="CMP_006")
    bd = analyze_dimension_breakdown(
        df=df,
        dimension="country",
        metric="ctr",
        baseline_start="2026-09-09",
        baseline_end="2026-10-08",
        current_start="2026-10-09",
        current_end="2026-10-15",
    )
    assert bd.mix_shift_detected is True
    assert bd.simpsons_paradox_suspected is True
    assert bd.total_change is not None and bd.total_change < 0
    assert bd.rate_effect is not None and bd.rate_effect > 0
    assert bd.mix_effect is not None and bd.mix_effect < 0
    assert math.isclose(bd.rate_effect + bd.mix_effect, bd.total_change, abs_tol=1e-4)


def test_minimal_12_column_csv_degrades_gracefully() -> None:
    df = pd.DataFrame(
        [
            {col: val for col, val in zip(
                REQUIRED_COLUMNS,
                ["2026-10-01", "M1", "MinCamp", "AG1", "CR1", "US", "iOS", 5000, 100, 10, 80.0, 200.0]
            )},
            {col: val for col, val in zip(
                REQUIRED_COLUMNS,
                ["2026-10-02", "M1", "MinCamp", "AG1", "CR1", "US", "iOS", 5000, 120, 12, 90.0, 270.0]
            )},
        ]
    )
    store = AdDataStore(df, source_name="minimal.csv", is_synthetic=False)
    assert store.quality_summary.has_optional_diagnostics is False
    comp = AnalyticsEngine.compare_periods(
        store.query_filtered(),
        baseline_start="2026-10-01",
        baseline_end="2026-10-01",
        current_start="2026-10-02",
        current_end="2026-10-02",
    )
    assert comp.pct_deltas["ctr"] == pytest.approx(0.20, rel=1e-4)
    assert comp.baseline.lp_view_rate is None

