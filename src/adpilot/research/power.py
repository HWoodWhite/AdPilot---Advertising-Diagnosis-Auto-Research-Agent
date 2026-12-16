"""Deterministic A/B test sample size and duration calculator (no external stats bloat)."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Optional

from adpilot.schemas.report import SampleSizeEstimate

_STD_NORM = NormalDist(mu=0.0, sigma=1.0)


def estimate_proportion_sample_size(
    metric_name: str,
    baseline_rate: Optional[float],
    relative_mde: float = 0.10,
    alpha: float = 0.05,
    power: float = 0.80,
    daily_traffic: Optional[float] = None,
    language: str = "zh",
) -> SampleSizeEstimate:
    """Compute two-arm equal-split sample size and estimated runtime for a binomial rate metric."""
    if baseline_rate is None or baseline_rate <= 0.0 or baseline_rate >= 1.0:
        note = (
            "基线比率缺失或不在 (0, 1) 区间内，无法进行可靠的统计功效样本量估算。"
            if language == "zh"
            else "Baseline rate is undefined or outside (0, 1); cannot compute reliable statistical power estimate."
        )
        return SampleSizeEstimate(
            metric_name=metric_name,
            baseline_rate=baseline_rate,
            relative_mde=relative_mde,
            alpha=alpha,
            power=power,
            daily_traffic_observed=daily_traffic,
            feasible_within_28d=False,
            feasibility_note=note,
        )

    p1 = float(baseline_rate)
    p2 = min(0.999999, p1 * (1.0 + relative_mde))
    abs_mde = abs(p2 - p1)
    if abs_mde <= 1e-12:
        return SampleSizeEstimate(
            metric_name=metric_name,
            baseline_rate=round(p1, 6),
            relative_mde=relative_mde,
            alpha=alpha,
            power=power,
            feasible_within_28d=False,
            feasibility_note="Absolute MDE is effectively zero.",
        )

    p_bar = 0.5 * (p1 + p2)
    z_alpha = _STD_NORM.inv_cdf(1.0 - alpha / 2.0)
    z_beta = _STD_NORM.inv_cdf(power)

    numerator = (
        z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    n_per_arm = int(math.ceil(numerator / (abs_mde**2)))
    n_total = 2 * n_per_arm

    est_days: Optional[int] = None
    feasible: Optional[bool] = None
    if daily_traffic is not None and daily_traffic > 0:
        est_days = int(math.ceil(n_total / daily_traffic))
        feasible = est_days <= 28
        if language == "zh":
            if feasible:
                note = (
                    f"按当前日均流量 {daily_traffic:,.0f} 估算，检出 {relative_mde:.0%} 相对变化约需 {est_days} 天"
                    f"（每组 {n_per_arm:,}，总计 {n_total:,}），建议至少跑满 7–14 天覆盖完整周周期。"
                )
            else:
                note = (
                    f"警告：当前日均流量仅 {daily_traffic:,.0f}，检出 {relative_mde:.0%} 相对变化预计需 {est_days} 天"
                    f"（总样本 {n_total:,}），超过 28 天窗口；建议合并更高流量层级或增大 MDE。"
                )
        else:
            if feasible:
                note = (
                    f"At observed daily traffic ({daily_traffic:,.0f}/day), detecting a {relative_mde:.0%} relative lift "
                    f"requires ~{est_days} day(s) ({n_per_arm:,}/arm, {n_total:,} total); run >=7–14 days for weekly seasonality."
                )
            else:
                note = (
                    f"Low traffic warning: at {daily_traffic:,.0f}/day, detecting {relative_mde:.0%} relative lift "
                    f"needs ~{est_days} days ({n_total:,} total > 28d budget); aggregate traffic or test a larger MDE."
                )
    else:
        note = (
            f"每组所需样本量 {n_per_arm:,}（总计 {n_total:,}），缺省日均流量无法估算天数。"
            if language == "zh"
            else f"Requires {n_per_arm:,}/arm ({n_total:,} total); daily traffic unavailable to estimate runtime."
        )

    return SampleSizeEstimate(
        metric_name=metric_name,
        baseline_rate=round(p1, 6),
        relative_mde=relative_mde,
        absolute_mde=round(abs_mde, 6),
        alpha=alpha,
        power=power,
        required_sample_per_arm=n_per_arm,
        required_total_sample=n_total,
        daily_traffic_observed=round(daily_traffic, 2) if daily_traffic is not None else None,
        estimated_days=est_days,
        feasible_within_28d=feasible,
        feasibility_note=note,
    )
