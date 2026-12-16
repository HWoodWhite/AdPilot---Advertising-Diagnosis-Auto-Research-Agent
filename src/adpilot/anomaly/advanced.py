"""Advanced deterministic statistical anomaly detectors: Robust MAD, EWMA, CUSUM, and Seasonal Residual Z."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import math
from typing import Optional
import numpy as np


@dataclass
class AdvancedSignalResult:
    modified_z_score: Optional[float] = None
    ewma_value: Optional[float] = None
    ewma_breach: bool = False
    cusum_score: Optional[float] = None
    cusum_breach: bool = False
    cusum_changepoint_date: Optional[str] = None
    seasonal_z_score: Optional[float] = None
    seasonality_suppressed: bool = False
    triggered_methods: list[str] = field(default_factory=list)


def _robust_center_and_scale(b_vals: np.ndarray) -> tuple[float, float]:
    mean = float(np.mean(b_vals))
    std = float(np.std(b_vals, ddof=1)) if len(b_vals) > 1 else 0.0
    med = float(np.median(b_vals))
    mad = float(np.median(np.abs(b_vals - med)))
    robust_sigma = 1.4826 * mad
    if robust_sigma <= 1e-9:
        iqr = float(np.percentile(b_vals, 75) - np.percentile(b_vals, 25))
        if iqr > 1e-9:
            robust_sigma = iqr / 1.34898
    if robust_sigma > 1e-9 and std > 1e-9:
        if std > 2.2 * robust_sigma:
            return med, robust_sigma
        return mean, min(std, robust_sigma * 1.15)
    if std > 1e-9:
        return mean, std
    return med, robust_sigma


def compute_modified_z_score(
    baseline_vals: np.ndarray, current_mean: float
) -> Optional[float]:
    """Iglewicz-Hoaglin Modified Z-Score using Median & MAD (IQR/1.349 fallback when MAD=0)."""
    if len(baseline_vals) < 3:
        return None
    med = float(np.median(baseline_vals))
    mad = float(np.median(np.abs(baseline_vals - med)))
    if mad > 1e-9:
        return float(0.6745 * (current_mean - med) / mad)
    # Fallback to IQR/1.349 when >50% of baseline values tie at the exact median
    iqr = float(np.percentile(baseline_vals, 75) - np.percentile(baseline_vals, 25))
    if iqr > 1e-9:
        sigma_iqr = iqr / 1.34898
        return float((current_mean - med) / sigma_iqr)
    return None


def compute_ewma_signal(
    baseline_vals: np.ndarray,
    current_vals: np.ndarray,
    direction: str,
    lam: float = 0.30,
    control_l: float = 2.7,
) -> tuple[Optional[float], bool]:
    """Exponentially Weighted Moving Average (EWMA) control chart over current window."""
    if len(baseline_vals) < 3 or len(current_vals) == 0:
        return None, False
    center, scale = _robust_center_and_scale(baseline_vals)
    if scale <= 1e-9:
        return float(np.mean(current_vals)), False

    z_prev = center
    ewma_trace: list[float] = []
    for x in current_vals:
        z_t = lam * float(x) + (1.0 - lam) * z_prev
        ewma_trace.append(z_t)
        z_prev = z_t

    limit = control_l * scale * math.sqrt(lam / (2.0 - lam))
    if direction == "drop":
        breach = bool(min(ewma_trace) < center - limit)
    else:
        breach = bool(max(ewma_trace) > center + limit)
    return float(ewma_trace[-1]), breach


def compute_cusum_changepoint(
    base_dates: list[str],
    baseline_vals: np.ndarray,
    curr_dates: list[str],
    current_vals: np.ndarray,
    direction: str,
    slack_k: float = 0.5,
    threshold_h: float = 4.0,
) -> tuple[Optional[float], bool, Optional[str]]:
    """One-sided tabular CUSUM for gradual drift detection and changepoint estimation."""
    if len(baseline_vals) < 3 or len(current_vals) == 0:
        return None, False, None
    center, scale = _robust_center_and_scale(baseline_vals)
    if scale <= 1e-9:
        return None, False, None

    all_dates = list(base_dates) + list(curr_dates)
    all_vals = np.concatenate([baseline_vals, current_vals])
    n_base = len(baseline_vals)

    s_t = 0.0
    run_start_idx = 0
    best_score = -1.0
    best_start_idx: Optional[int] = None

    for idx, x in enumerate(all_vals):
        z = (float(x) - center) / scale
        contrib = (-z - slack_k) if direction == "drop" else (z - slack_k)
        next_s = max(0.0, s_t + contrib)
        if s_t <= 1e-12 and next_s > 0.0:
            run_start_idx = idx
        elif next_s <= 1e-12:
            run_start_idx = idx + 1
        s_t = next_s

        if idx >= n_base and s_t > best_score:
            best_score = s_t
            best_start_idx = min(run_start_idx, len(all_dates) - 1)

    if best_score < 0.0:
        return 0.0, False, None

    breach = bool(best_score >= threshold_h)
    cp_date = (
        str(all_dates[best_start_idx])
        if (breach and best_start_idx is not None)
        else None
    )
    return float(best_score), breach, cp_date


def compute_seasonal_residual_z(
    base_dates: list[str],
    baseline_vals: np.ndarray,
    curr_dates: list[str],
    current_vals: np.ndarray,
) -> tuple[Optional[float], bool]:
    """Day-of-week seasonal adjustment; suppresses false alarms on weekend/weekday swings."""
    if len(baseline_vals) < 14 or len(current_vals) == 0:
        return None, False

    b_dows = [datetime.strptime(d, "%Y-%m-%d").weekday() for d in base_dates]
    c_dows = [datetime.strptime(d, "%Y-%m-%d").weekday() for d in curr_dates]

    overall_mean = float(np.mean(baseline_vals))
    dow_buckets: dict[int, list[float]] = {w: [] for w in range(7)}
    for w, v in zip(b_dows, baseline_vals):
        dow_buckets[w].append(float(v))

    dow_offsets = {
        w: (float(np.mean(vals)) - overall_mean if len(vals) >= 2 else 0.0)
        for w, vals in dow_buckets.items()
    }

    base_resid = np.array(
        [float(v) - dow_offsets[w] for w, v in zip(b_dows, baseline_vals)],
        dtype=float,
    )
    curr_resid = np.array(
        [float(v) - dow_offsets[w] for w, v in zip(c_dows, current_vals)],
        dtype=float,
    )

    var_raw = float(np.var(baseline_vals, ddof=1))
    var_resid = float(np.var(base_resid, ddof=1))
    explained_ratio = (1.0 - (var_resid / var_raw)) if var_raw > 1e-12 else 0.0

    resid_std = float(np.std(base_resid, ddof=1)) if len(base_resid) > 1 else 0.0
    diff_resid = float(np.mean(curr_resid)) - float(np.mean(base_resid))
    if resid_std <= 1e-9:
        if var_raw > 1e-12 and explained_ratio >= 0.45 and abs(diff_resid) <= 1e-6:
            return 0.0, True
        return None, False

    seasonal_z = float(diff_resid / resid_std)
    suppress = bool(explained_ratio >= 0.45 and abs(seasonal_z) < 1.8)
    return seasonal_z, suppress


def compute_advanced_signals(
    base_dates: list[str],
    baseline_vals: np.ndarray,
    curr_dates: list[str],
    current_vals: np.ndarray,
    direction: str,
) -> AdvancedSignalResult:
    """Run all advanced statistical time-series detectors on a daily KPI series."""
    curr_mean = float(np.mean(current_vals)) if len(current_vals) else 0.0
    mod_z = compute_modified_z_score(baseline_vals, curr_mean)
    ewma_val, ewma_breach = compute_ewma_signal(baseline_vals, current_vals, direction)
    cusum_score, cusum_breach, cusum_cp = compute_cusum_changepoint(
        base_dates, baseline_vals, curr_dates, current_vals, direction
    )
    seasonal_z, suppress = compute_seasonal_residual_z(
        base_dates, baseline_vals, curr_dates, current_vals
    )

    triggered: list[str] = []
    if mod_z is not None and (
        (direction == "drop" and mod_z <= -2.5)
        or (direction == "spike" and mod_z >= 2.5)
    ):
        triggered.append("mad_modified_z")
    if ewma_breach:
        triggered.append("ewma")
    if cusum_breach:
        triggered.append("cusum")
    if seasonal_z is not None and (
        (direction == "drop" and seasonal_z <= -2.0)
        or (direction == "spike" and seasonal_z >= 2.0)
    ):
        triggered.append("seasonal_z")

    return AdvancedSignalResult(
        modified_z_score=round(mod_z, 3) if mod_z is not None else None,
        ewma_value=round(ewma_val, 6) if ewma_val is not None else None,
        ewma_breach=ewma_breach,
        cusum_score=round(cusum_score, 3) if cusum_score is not None else None,
        cusum_breach=cusum_breach,
        cusum_changepoint_date=cusum_cp,
        seasonal_z_score=round(seasonal_z, 3) if seasonal_z is not None else None,
        seasonality_suppressed=suppress,
        triggered_methods=triggered,
    )
