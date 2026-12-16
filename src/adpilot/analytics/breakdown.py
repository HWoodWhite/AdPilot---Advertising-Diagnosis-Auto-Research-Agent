"""Multi-dimensional contribution & Kitagawa rate-vs-mix (Mix-Shift / Simpson's Paradox) analysis."""

from __future__ import annotations

from typing import Literal, Optional
import pandas as pd

from adpilot.analytics.engine import safe_divide, safe_pct_change
from adpilot.schemas.metrics import DimensionBreakdownResult, SegmentContribution

RATIO_METRIC_DEFS: dict[str, tuple[str, str]] = {
    "ctr": ("clicks", "impressions"),
    "cvr": ("conversions", "clicks"),
    "cpa": ("spend", "conversions"),
    "roas": ("revenue", "spend"),
}


def analyze_dimension_breakdown(
    df: pd.DataFrame,
    dimension: Literal["country", "device", "creative_id", "ad_group_id"],
    metric: Literal["ctr", "cvr", "cpa", "roas", "impressions", "spend"],
    baseline_start: str,
    baseline_end: str,
    current_start: str,
    current_end: str,
) -> DimensionBreakdownResult:
    """Decompose overall metric change across a dimension into rate effect vs mix effect."""
    base_df = df[(df["date"] >= baseline_start) & (df["date"] <= baseline_end)]
    curr_df = df[(df["date"] >= current_start) & (df["date"] <= current_end)]

    if metric in RATIO_METRIC_DEFS:
        num_col, den_col = RATIO_METRIC_DEFS[metric]
        return _decompose_ratio_metric(
            base_df=base_df,
            curr_df=curr_df,
            dimension=dimension,
            metric=metric,
            num_col=num_col,
            den_col=den_col,
        )
    return _decompose_volume_metric(
        base_df=base_df, curr_df=curr_df, dimension=dimension, metric=metric
    )


def _decompose_ratio_metric(
    base_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    dimension: Literal["country", "device", "creative_id", "ad_group_id"],
    metric: Literal["ctr", "cvr", "cpa", "roas"],
    num_col: str,
    den_col: str,
) -> DimensionBreakdownResult:
    base_tot_num = float(base_df[num_col].sum()) if len(base_df) else 0.0
    base_tot_den = float(base_df[den_col].sum()) if len(base_df) else 0.0
    curr_tot_num = float(curr_df[num_col].sum()) if len(curr_df) else 0.0
    curr_tot_den = float(curr_df[den_col].sum()) if len(curr_df) else 0.0

    base_overall = safe_divide(base_tot_num, base_tot_den)
    curr_overall = safe_divide(curr_tot_num, curr_tot_den)

    if base_overall is None or curr_overall is None:
        return DimensionBreakdownResult(
            dimension=dimension,
            metric=metric,
            baseline_overall=base_overall,
            current_overall=curr_overall,
            summary_note=(
                f"Insufficient denominator ({den_col}) in baseline or current period to decompose {metric.upper()} by {dimension}."
            ),
        )

    total_change = curr_overall - base_overall

    b_grp = (
        base_df.groupby(dimension, dropna=False)[[num_col, den_col]]
        .sum()
        .to_dict(orient="index")
        if len(base_df)
        else {}
    )
    c_grp = (
        curr_df.groupby(dimension, dropna=False)[[num_col, den_col]]
        .sum()
        .to_dict(orient="index")
        if len(curr_df)
        else {}
    )

    segments = sorted(set(b_grp.keys()) | set(c_grp.keys()), key=lambda x: str(x))
    contributions: list[SegmentContribution] = []
    total_rate_effect = 0.0
    total_mix_effect = 0.0

    for seg in segments:
        b_num = float(b_grp.get(seg, {}).get(num_col, 0.0))
        b_den = float(b_grp.get(seg, {}).get(den_col, 0.0))
        c_num = float(c_grp.get(seg, {}).get(num_col, 0.0))
        c_den = float(c_grp.get(seg, {}).get(den_col, 0.0))

        w_b = b_den / base_tot_den if base_tot_den > 0 else 0.0
        w_c = c_den / curr_tot_den if curr_tot_den > 0 else 0.0

        r_b_raw = safe_divide(b_num, b_den)
        r_c_raw = safe_divide(c_num, c_den)

        # Impute missing period rate with the observed period rate so Kitagawa identity holds exactly.
        r_b = r_b_raw if r_b_raw is not None else (r_c_raw if r_c_raw is not None else 0.0)
        r_c = r_c_raw if r_c_raw is not None else (r_b_raw if r_b_raw is not None else 0.0)

        rate_contrib = 0.5 * (w_b + w_c) * (r_c - r_b)
        mix_contrib = 0.5 * (r_b + r_c) * (w_c - w_b)
        impact = rate_contrib + mix_contrib

        total_rate_effect += rate_contrib
        total_mix_effect += mix_contrib

        contributions.append(
            SegmentContribution(
                segment_value=str(seg),
                baseline_weight=round(w_b, 6),
                current_weight=round(w_c, 6),
                weight_delta=round(w_c - w_b, 6),
                baseline_metric=round(r_b_raw, 6) if r_b_raw is not None else None,
                current_metric=round(r_c_raw, 6) if r_c_raw is not None else None,
                metric_pct_change=(
                    round(p, 6)
                    if (p := safe_pct_change(r_b_raw, r_c_raw)) is not None
                    else None
                ),
                rate_contribution=round(rate_contrib, 8),
                mix_contribution=round(mix_contrib, 8),
                total_impact=round(impact, 8),
                baseline_numerator=b_num,
                baseline_denominator=b_den,
                current_numerator=c_num,
                current_denominator=c_den,
            )
        )

    contributions.sort(key=lambda s: abs(s.total_impact), reverse=True)

    abs_total = abs(total_change)
    mix_share: Optional[float] = None
    mix_shift_detected = False
    simpsons_paradox_suspected = False

    if abs_total > 1e-12:
        mix_share = abs(total_mix_effect) / abs_total
        # Mix-shift is significant if composition shift accounts for >= 55% of total delta
        # and moves in the same direction as the aggregate change.
        if (
            total_mix_effect * total_change > 0
            and abs(total_mix_effect) >= 0.55 * abs_total
        ):
            mix_shift_detected = True
            if (total_rate_effect * total_change <= 0) or (
                abs(total_rate_effect) < 0.25 * abs_total
            ):
                simpsons_paradox_suspected = True

    if simpsons_paradox_suspected:
        note = (
            f"Simpson's Paradox / Traffic Mix-Shift suspected on {dimension}: aggregate {metric.upper()} "
            f"changed by {total_change:+.6f}, with mix_effect={total_mix_effect:+.6f} "
            f"({mix_share:.1%} of change) while within-segment rate_effect={total_rate_effect:+.6f}."
        )
    elif mix_shift_detected:
        note = (
            f"Significant {dimension} mix-shift contributed {mix_share:.1%} "
            f"({total_mix_effect:+.6f}) of the {metric.upper()} change ({total_change:+.6f})."
        )
    else:
        top = contributions[0] if contributions else None
        if top:
            note = (
                f"{metric.upper()} change ({total_change:+.6f}) across {dimension} is primarily driven "
                f"by within-segment rate shift (rate_effect={total_rate_effect:+.6f}); "
                f"top contributor: {top.segment_value} (impact={top.total_impact:+.6f})."
            )
        else:
            note = f"No segments available for {dimension}."

    return DimensionBreakdownResult(
        dimension=dimension,
        metric=metric,
        baseline_overall=round(base_overall, 6),
        current_overall=round(curr_overall, 6),
        total_change=round(total_change, 6),
        rate_effect=round(total_rate_effect, 6),
        mix_effect=round(total_mix_effect, 6),
        mix_share_of_change=round(mix_share, 4) if mix_share is not None else None,
        mix_shift_detected=mix_shift_detected,
        simpsons_paradox_suspected=simpsons_paradox_suspected,
        top_contributors=contributions,
        summary_note=note,
    )


def _decompose_volume_metric(
    base_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    dimension: Literal["country", "device", "creative_id", "ad_group_id"],
    metric: Literal["impressions", "spend"],
) -> DimensionBreakdownResult:
    b_tot = float(base_df[metric].sum()) if len(base_df) else 0.0
    c_tot = float(curr_df[metric].sum()) if len(curr_df) else 0.0

    b_days = max(1, int(base_df["date"].nunique())) if len(base_df) else 1
    c_days = max(1, int(curr_df["date"].nunique())) if len(curr_df) else 1

    # Compare daily average so periods of unequal length (e.g., 38d vs 7d) compare fairly
    b_daily_tot = b_tot / b_days
    c_daily_tot = c_tot / c_days
    total_change = c_daily_tot - b_daily_tot

    b_grp = base_df.groupby(dimension, dropna=False)[metric].sum().to_dict() if len(base_df) else {}
    c_grp = curr_df.groupby(dimension, dropna=False)[metric].sum().to_dict() if len(curr_df) else {}

    segments = sorted(set(b_grp.keys()) | set(c_grp.keys()), key=lambda x: str(x))
    contributions: list[SegmentContribution] = []

    for seg in segments:
        b_seg_daily = float(b_grp.get(seg, 0.0)) / b_days
        c_seg_daily = float(c_grp.get(seg, 0.0)) / c_days
        w_b = b_seg_daily / b_daily_tot if b_daily_tot > 0 else 0.0
        w_c = c_seg_daily / c_daily_tot if c_daily_tot > 0 else 0.0
        delta = c_seg_daily - b_seg_daily
        contributions.append(
            SegmentContribution(
                segment_value=str(seg),
                baseline_weight=round(w_b, 6),
                current_weight=round(w_c, 6),
                weight_delta=round(w_c - w_b, 6),
                baseline_metric=round(b_seg_daily, 2),
                current_metric=round(c_seg_daily, 2),
                metric_pct_change=(
                    round(p, 6)
                    if (p := safe_pct_change(b_seg_daily, c_seg_daily)) is not None
                    else None
                ),
                rate_contribution=round(delta, 4),
                mix_contribution=0.0,
                total_impact=round(delta, 4),
                baseline_numerator=float(b_grp.get(seg, 0.0)),
                baseline_denominator=float(b_days),
                current_numerator=float(c_grp.get(seg, 0.0)),
                current_denominator=float(c_days),
            )
        )

    contributions.sort(key=lambda s: abs(s.total_impact), reverse=True)
    top = contributions[0] if contributions else None
    note = (
        f"Daily {metric} changed by {total_change:+.2f}/day across {dimension}"
        + (f"; top driver: {top.segment_value} ({top.total_impact:+.2f}/day)." if top else ".")
    )

    return DimensionBreakdownResult(
        dimension=dimension,
        metric=metric,
        baseline_overall=round(b_daily_tot, 2),
        current_overall=round(c_daily_tot, 2),
        total_change=round(total_change, 2),
        rate_effect=None,
        mix_effect=None,
        mix_share_of_change=None,
        mix_shift_detected=False,
        simpsons_paradox_suspected=False,
        top_contributors=contributions,
        summary_note=note,
    )
