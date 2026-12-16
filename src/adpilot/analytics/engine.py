"""Deterministic advertising KPI calculation engine (Module A)."""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd

from adpilot.schemas.metrics import (
    ALLOWED_DIMENSIONS,
    OPTIONAL_DIAGNOSTIC_COLUMNS,
    DimensionMetricRow,
    MetricSummary,
    PeriodComparison,
)


def safe_divide(numerator: float, denominator: float) -> Optional[float]:
    """Return numerator / denominator or None if denominator <= 0 or non-finite."""
    if denominator is None or numerator is None:
        return None
    if not np.isfinite(denominator) or not np.isfinite(numerator) or denominator <= 0:
        return None
    val = float(numerator) / float(denominator)
    return float(val) if np.isfinite(val) else None


def safe_pct_change(baseline: Optional[float], current: Optional[float]) -> Optional[float]:
    """Return (current - baseline) / abs(baseline) or None when undefined."""
    if baseline is None or current is None:
        return None
    if not np.isfinite(baseline) or not np.isfinite(current) or baseline == 0:
        return None
    return float((current - baseline) / abs(baseline))


def _weighted_avg(df: pd.DataFrame, col: str, weight_col: str = "impressions") -> Optional[float]:
    if col not in df.columns or len(df) == 0:
        return None
    sub = df[[col, weight_col]].dropna(subset=[col])
    if len(sub) == 0:
        return None
    weights = sub[weight_col].astype(float)
    if float(weights.sum()) > 0:
        return float(np.average(sub[col].astype(float), weights=weights))
    return float(sub[col].astype(float).mean())


class AnalyticsEngine:
    """Pure deterministic Pandas/NumPy engine for advertising KPIs."""

    @staticmethod
    def compute_metrics(df: pd.DataFrame) -> MetricSummary:
        if df is None or len(df) == 0:
            return MetricSummary()

        impressions = int(df["impressions"].sum())
        clicks = int(df["clicks"].sum())
        conversions = int(df["conversions"].sum())
        spend = float(round(float(df["spend"].sum()), 6))
        revenue = float(round(float(df["revenue"].sum()), 6))

        ctr = safe_divide(clicks, impressions)
        cvr = safe_divide(conversions, clicks)
        cpc = safe_divide(spend, clicks)
        cpm = safe_divide(spend * 1000.0, impressions)
        cpa = safe_divide(spend, conversions)
        roas = safe_divide(revenue, spend)

        available_opt = [c for c in OPTIONAL_DIAGNOSTIC_COLUMNS if c in df.columns]
        lp_view_rate: Optional[float] = None
        if "landing_page_views" in df.columns:
            lp_views = float(df["landing_page_views"].fillna(0).sum())
            lp_view_rate = safe_divide(lp_views, clicks)

        avg_frequency = _weighted_avg(df, "frequency")
        avg_bid = _weighted_avg(df, "avg_bid")
        target_cpa = _weighted_avg(df, "target_cpa")
        avg_win_rate = _weighted_avg(df, "auction_win_rate")

        dominant_bid_strategy: Optional[str] = None
        if "bid_strategy" in df.columns and len(df) > 0:
            grouped = (
                df.groupby("bid_strategy", dropna=False)["impressions"]
                .sum()
                .sort_values(ascending=False)
            )
            if len(grouped) > 0:
                dominant_bid_strategy = str(grouped.index[0])

        date_start = str(df["date"].min()) if "date" in df.columns else None
        date_end = str(df["date"].max()) if "date" in df.columns else None

        return MetricSummary(
            impressions=impressions,
            clicks=clicks,
            conversions=conversions,
            spend=round(spend, 4),
            revenue=round(revenue, 4),
            ctr=round(ctr, 6) if ctr is not None else None,
            cvr=round(cvr, 6) if cvr is not None else None,
            cpc=round(cpc, 4) if cpc is not None else None,
            cpm=round(cpm, 4) if cpm is not None else None,
            cpa=round(cpa, 4) if cpa is not None else None,
            roas=round(roas, 4) if roas is not None else None,
            lp_view_rate=round(lp_view_rate, 6) if lp_view_rate is not None else None,
            avg_frequency=round(avg_frequency, 3) if avg_frequency is not None else None,
            avg_bid=round(avg_bid, 4) if avg_bid is not None else None,
            target_cpa=round(target_cpa, 4) if target_cpa is not None else None,
            avg_win_rate=round(avg_win_rate, 4) if avg_win_rate is not None else None,
            dominant_bid_strategy=dominant_bid_strategy,
            available_optional_columns=available_opt,
            row_count=len(df),
            date_start=date_start,
            date_end=date_end,
        )

    @classmethod
    def aggregate_by_dimension(
        cls, df: pd.DataFrame, group_by: list[str]
    ) -> list[DimensionMetricRow]:
        if not group_by:
            return []
        for col in group_by:
            if col not in ALLOWED_DIMENSIONS:
                raise ValueError(f"Unsupported grouping dimension: {col}")
        if df is None or len(df) == 0:
            return []

        rows: list[DimensionMetricRow] = []
        grouped = df.groupby(group_by, sort=True, dropna=False)
        for keys, sub_df in grouped:
            if not isinstance(keys, tuple):
                keys = (keys,)
            dim_dict = {col: str(val) for col, val in zip(group_by, keys)}
            metrics = cls.compute_metrics(sub_df)
            rows.append(DimensionMetricRow(dimensions=dim_dict, metrics=metrics))
        return rows

    @classmethod
    def compare_periods(
        cls,
        df: pd.DataFrame,
        baseline_start: str,
        baseline_end: str,
        current_start: str,
        current_end: str,
        scope_description: str = "Filtered Scope",
    ) -> PeriodComparison:
        if df is None or len(df) == 0:
            empty = MetricSummary()
            return PeriodComparison(
                scope_description=scope_description,
                baseline_start=baseline_start,
                baseline_end=baseline_end,
                current_start=current_start,
                current_end=current_end,
                baseline_days=0,
                current_days=0,
                baseline=empty,
                current=empty,
            )

        base_df = df[(df["date"] >= baseline_start) & (df["date"] <= baseline_end)]
        curr_df = df[(df["date"] >= current_start) & (df["date"] <= current_end)]

        base_m = cls.compute_metrics(base_df)
        curr_m = cls.compute_metrics(curr_df)

        kpi_names = [
            "impressions",
            "clicks",
            "conversions",
            "spend",
            "revenue",
            "ctr",
            "cvr",
            "cpc",
            "cpm",
            "cpa",
            "roas",
        ]
        abs_deltas: dict[str, Optional[float]] = {}
        pct_deltas: dict[str, Optional[float]] = {}

        for name in kpi_names:
            b_val = getattr(base_m, name)
            c_val = getattr(curr_m, name)
            if b_val is not None and c_val is not None:
                abs_deltas[name] = round(float(c_val) - float(b_val), 6)
            else:
                abs_deltas[name] = None
            pct = safe_pct_change(
                float(b_val) if b_val is not None else None,
                float(c_val) if c_val is not None else None,
            )
            pct_deltas[name] = round(pct, 6) if pct is not None else None

        return PeriodComparison(
            scope_description=scope_description,
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            baseline_days=int(base_df["date"].nunique()) if len(base_df) else 0,
            current_days=int(curr_df["date"].nunique()) if len(curr_df) else 0,
            baseline=base_m,
            current=curr_m,
            abs_deltas=abs_deltas,
            pct_deltas=pct_deltas,
        )
