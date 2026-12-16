"""Explainable statistical anomaly detection for advertising KPIs (Module B)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional
import numpy as np
import pandas as pd

from adpilot.analytics.engine import AnalyticsEngine, safe_divide, safe_pct_change
from adpilot.anomaly.advanced import compute_advanced_signals
from adpilot.schemas.anomaly import (
    AnomalyReport,
    AnomalyStatus,
    AnomalyType,
    FunnelStage,
    ObservedAnomaly,
    PossibleCause,
)


@dataclass(frozen=True)
class AnomalyRuleConfig:
    anomaly_type: AnomalyType
    metric: str
    direction: str  # "drop" or "spike"
    pct_threshold: float  # negative for drop, positive for spike
    z_threshold: float = 2.0
    prop_z_threshold: float = 1.96
    min_baseline_days: int = 7
    min_current_days: int = 2
    min_impressions: int = 0
    min_clicks: int = 0
    min_conversions: int = 0
    min_spend: float = 0.0


ANOMALY_RULES: list[AnomalyRuleConfig] = [
    AnomalyRuleConfig(
        anomaly_type=AnomalyType.ctr_drop,
        metric="ctr",
        direction="drop",
        pct_threshold=-0.15,
        min_impressions=1000,
    ),
    AnomalyRuleConfig(
        anomaly_type=AnomalyType.cvr_drop,
        metric="cvr",
        direction="drop",
        pct_threshold=-0.15,
        min_clicks=50,
    ),
    AnomalyRuleConfig(
        anomaly_type=AnomalyType.cpa_spike,
        metric="cpa",
        direction="spike",
        pct_threshold=0.20,
        min_conversions=10,
    ),
    AnomalyRuleConfig(
        anomaly_type=AnomalyType.roas_drop,
        metric="roas",
        direction="drop",
        pct_threshold=-0.15,
        min_spend=50.0,
    ),
    AnomalyRuleConfig(
        anomaly_type=AnomalyType.spend_spike,
        metric="spend",
        direction="spike",
        pct_threshold=0.25,
        min_impressions=1000,
        min_spend=50.0,
    ),
    AnomalyRuleConfig(
        anomaly_type=AnomalyType.impressions_drop,
        metric="impressions",
        direction="drop",
        pct_threshold=-0.25,
        min_impressions=1000,
    ),
]


def _two_proportion_z(
    num1: float, den1: float, num2: float, den2: float
) -> Optional[float]:
    if den1 <= 0 or den2 <= 0:
        return None
    p1 = num1 / den1
    p2 = num2 / den2
    p_pool = (num1 + num2) / (den1 + den2)
    if p_pool <= 0 or p_pool >= 1:
        return None
    se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / den1 + 1.0 / den2))
    if se <= 1e-12:
        return None
    return float((p2 - p1) / se)


def _daily_metric_series(daily_df: pd.DataFrame, metric: str) -> pd.Series:
    if metric == "ctr":
        return daily_df.apply(
            lambda r: safe_divide(r["clicks"], r["impressions"]), axis=1
        )
    if metric == "cvr":
        return daily_df.apply(
            lambda r: safe_divide(r["conversions"], r["clicks"]), axis=1
        )
    if metric == "cpa":
        return daily_df.apply(
            lambda r: safe_divide(r["spend"], r["conversions"]), axis=1
        )
    if metric == "roas":
        return daily_df.apply(
            lambda r: safe_divide(r["revenue"], r["spend"]), axis=1
        )
    if metric in {"spend", "impressions"}:
        return daily_df[metric].astype(float)
    raise ValueError(f"Unsupported anomaly metric: {metric}")


class AnomalyDetector:
    """Detect KPI anomalies with explainable statistical baselines and Insufficient Evidence gates."""

    @staticmethod
    def resolve_windows(
        df: pd.DataFrame,
        baseline_days: int = 30,
        current_days: int = 7,
        reference_end_date: Optional[str] = None,
    ) -> tuple[str, str, str, str]:
        if df is None or len(df) == 0:
            return ("", "", "", "")
        all_dates = sorted(df["date"].unique().tolist())
        max_date = reference_end_date if reference_end_date else all_dates[-1]
        max_dt = datetime.strptime(max_date, "%Y-%m-%d").date()

        # If dataset is short (<= current_days), split cleanly without empty baseline if possible
        curr_start_dt = max_dt - timedelta(days=current_days - 1)
        base_end_dt = curr_start_dt - timedelta(days=1)
        base_start_dt = base_end_dt - timedelta(days=baseline_days - 1)

        return (
            base_start_dt.isoformat(),
            base_end_dt.isoformat(),
            curr_start_dt.isoformat(),
            max_dt.isoformat(),
        )

    @classmethod
    def detect(
        cls,
        df: pd.DataFrame,
        scope: str = "Filtered Scope",
        baseline_days: int = 30,
        current_days: int = 7,
        reference_end_date: Optional[str] = None,
        explicit_windows: Optional[tuple[str, str, str, str]] = None,
    ) -> AnomalyReport:
        if df is None or len(df) == 0:
            return AnomalyReport(
                scope=scope,
                baseline_start="",
                baseline_end="",
                current_start="",
                current_end="",
                possible_causes=[],
                verified_root_cause=None,
            )

        if explicit_windows is not None:
            b_start, b_end, c_start, c_end = explicit_windows
        else:
            b_start, b_end, c_start, c_end = cls.resolve_windows(
                df,
                baseline_days=baseline_days,
                current_days=current_days,
                reference_end_date=reference_end_date,
            )

        base_df = df[(df["date"] >= b_start) & (df["date"] <= b_end)]
        curr_df = df[(df["date"] >= c_start) & (df["date"] <= c_end)]

        base_daily = (
            base_df.groupby("date", as_index=False)[
                ["impressions", "clicks", "conversions", "spend", "revenue"]
            ]
            .sum()
            .sort_values("date")
        )
        curr_daily = (
            curr_df.groupby("date", as_index=False)[
                ["impressions", "clicks", "conversions", "spend", "revenue"]
            ]
            .sum()
            .sort_values("date")
        )

        base_summary = AnalyticsEngine.compute_metrics(base_df)
        curr_summary = AnalyticsEngine.compute_metrics(curr_df)

        n_base_days = len(base_daily)
        n_curr_days = len(curr_daily)

        observations: list[ObservedAnomaly] = []
        detected: list[ObservedAnomaly] = []
        insufficient: list[ObservedAnomaly] = []
        normal: list[ObservedAnomaly] = []

        for rule in ANOMALY_RULES:
            obs = cls._evaluate_rule(
                rule=rule,
                base_daily=base_daily,
                curr_daily=curr_daily,
                base_summary=base_summary,
                curr_summary=curr_summary,
                n_base_days=n_base_days,
                n_curr_days=n_curr_days,
            )
            observations.append(obs)
            if obs.status == AnomalyStatus.anomaly_detected:
                detected.append(obs)
            elif obs.status == AnomalyStatus.insufficient_evidence:
                insufficient.append(obs)
            else:
                normal.append(obs)

        causes = cls._infer_possible_causes(
            detected=detected,
            base_summary=base_summary,
            curr_summary=curr_summary,
            base_df=base_df,
            curr_df=curr_df,
        )

        return AnomalyReport(
            scope=scope,
            baseline_start=b_start,
            baseline_end=b_end,
            current_start=c_start,
            current_end=c_end,
            observations=observations,
            detected_anomalies=detected,
            insufficient_evidence_metrics=insufficient,
            normal_metrics=normal,
            possible_causes=causes,
            verified_root_cause=None,
            verification_status="unverified_observational_only",
        )

    @staticmethod
    def _evaluate_rule(
        rule: AnomalyRuleConfig,
        base_daily: pd.DataFrame,
        curr_daily: pd.DataFrame,
        base_summary,
        curr_summary,
        n_base_days: int,
        n_curr_days: int,
    ) -> ObservedAnomaly:
        # Determine baseline & current aggregate values
        if rule.metric in {"spend", "impressions"}:
            base_val = (
                float(getattr(base_summary, rule.metric)) / n_base_days
                if n_base_days > 0
                else None
            )
            curr_val = (
                float(getattr(curr_summary, rule.metric)) / n_curr_days
                if n_curr_days > 0
                else None
            )
        else:
            base_val = getattr(base_summary, rule.metric)
            curr_val = getattr(curr_summary, rule.metric)

        # Sample size metric for transparency
        if rule.metric in {"ctr", "impressions", "spend"}:
            s_base = base_summary.impressions
            s_curr = curr_summary.impressions
        elif rule.metric == "cvr":
            s_base = base_summary.clicks
            s_curr = curr_summary.clicks
        else:
            s_base = base_summary.conversions if rule.metric == "cpa" else int(base_summary.spend)
            s_curr = curr_summary.conversions if rule.metric == "cpa" else int(curr_summary.spend)

        # Gate 1: Insufficient Evidence checks BEFORE statistical testing
        reasons: list[str] = []
        if n_base_days < rule.min_baseline_days:
            reasons.append(
                f"baseline days ({n_base_days}) < minimum required ({rule.min_baseline_days})"
            )
        if n_curr_days < rule.min_current_days:
            reasons.append(
                f"current days ({n_curr_days}) < minimum required ({rule.min_current_days})"
            )
        if base_summary.impressions < rule.min_impressions or curr_summary.impressions < rule.min_impressions:
            reasons.append(
                f"impressions below minimum {rule.min_impressions} (base={base_summary.impressions}, curr={curr_summary.impressions})"
            )
        if base_summary.clicks < rule.min_clicks or curr_summary.clicks < rule.min_clicks:
            reasons.append(
                f"clicks below minimum {rule.min_clicks} (base={base_summary.clicks}, curr={curr_summary.clicks})"
            )
        if base_summary.conversions < rule.min_conversions or curr_summary.conversions < rule.min_conversions:
            reasons.append(
                f"conversions below minimum {rule.min_conversions} (base={base_summary.conversions}, curr={curr_summary.conversions})"
            )
        if base_summary.spend < rule.min_spend or curr_summary.spend < rule.min_spend:
            reasons.append(
                f"spend below minimum {rule.min_spend:.0f} (base={base_summary.spend:.2f}, curr={curr_summary.spend:.2f})"
            )
        if base_val is None or curr_val is None or (base_val <= 0):
            reasons.append(f"undefined or non-positive baseline/current {rule.metric.upper()}")

        if reasons:
            reason_str = "Insufficient Evidence: " + "; ".join(reasons)
            return ObservedAnomaly(
                metric=rule.metric,
                anomaly_type=rule.anomaly_type,
                status=AnomalyStatus.insufficient_evidence,
                baseline_value=round(base_val, 6) if base_val is not None else None,
                current_value=round(curr_val, 6) if curr_val is not None else None,
                sample_size_baseline=int(s_base),
                sample_size_current=int(s_curr),
                baseline_days=n_base_days,
                current_days=n_curr_days,
                insufficient_evidence_reason=reason_str,
                factual_summary=f"{rule.metric.upper()} ({rule.anomaly_type.value}): {reason_str}",
            )

        # Statistical Baseline on baseline daily series
        base_series_raw = _daily_metric_series(base_daily, rule.metric).dropna()
        curr_series_raw = _daily_metric_series(curr_daily, rule.metric).dropna()

        if len(base_series_raw) < 3 or len(curr_series_raw) == 0:
            reason_str = "Insufficient Evidence: fewer than 3 valid baseline daily observations."
            return ObservedAnomaly(
                metric=rule.metric,
                anomaly_type=rule.anomaly_type,
                status=AnomalyStatus.insufficient_evidence,
                baseline_value=round(base_val, 6),
                current_value=round(curr_val, 6),
                sample_size_baseline=int(s_base),
                sample_size_current=int(s_curr),
                baseline_days=n_base_days,
                current_days=n_curr_days,
                insufficient_evidence_reason=reason_str,
                factual_summary=f"{rule.metric.upper()}: {reason_str}",
            )

        b_vals = base_series_raw.astype(float).to_numpy()
        c_vals = curr_series_raw.astype(float).to_numpy()
        b_dates = [str(d) for d in base_daily.loc[base_series_raw.index, "date"].tolist()]
        c_dates = [str(d) for d in curr_daily.loc[curr_series_raw.index, "date"].tolist()]

        rolling_mean = float(np.mean(b_vals))
        rolling_std = float(np.std(b_vals, ddof=1)) if len(b_vals) > 1 else 0.0
        q1 = float(np.percentile(b_vals, 25))
        q3 = float(np.percentile(b_vals, 75))
        iqr = q3 - q1
        iqr_lower = q1 - 1.5 * iqr
        iqr_upper = q3 + 1.5 * iqr

        curr_daily_mean = float(np.mean(c_vals))
        z_score: Optional[float] = (
            float((curr_daily_mean - rolling_mean) / rolling_std)
            if rolling_std > 1e-9
            else None
        )

        prop_z: Optional[float] = None
        if rule.metric == "ctr":
            prop_z = _two_proportion_z(
                base_summary.clicks,
                base_summary.impressions,
                curr_summary.clicks,
                curr_summary.impressions,
            )
        elif rule.metric == "cvr":
            prop_z = _two_proportion_z(
                base_summary.conversions,
                base_summary.clicks,
                curr_summary.conversions,
                curr_summary.clicks,
            )

        adv = compute_advanced_signals(
            base_dates=b_dates,
            baseline_vals=b_vals,
            curr_dates=c_dates,
            current_vals=c_vals,
            direction=rule.direction,
        )

        abs_change = float(curr_val - base_val)
        pct_change = safe_pct_change(base_val, curr_val)

        if rule.direction == "drop":
            dir_magnitude_ok = pct_change is not None and pct_change <= rule.pct_threshold
            gradual_magnitude_ok = (
                pct_change is not None and pct_change <= rule.pct_threshold * 0.65
            )
            iqr_breach = bool(curr_daily_mean < iqr_lower)
            z_breach = z_score is not None and z_score <= -rule.z_threshold
            prop_breach = prop_z is not None and prop_z <= -rule.prop_z_threshold
            mad_breach = adv.modified_z_score is not None and adv.modified_z_score <= -2.5
            seasonal_ok = (
                adv.seasonal_z_score is None or adv.seasonal_z_score <= -2.0
            )
        else:
            dir_magnitude_ok = pct_change is not None and pct_change >= rule.pct_threshold
            gradual_magnitude_ok = (
                pct_change is not None and pct_change >= rule.pct_threshold * 0.65
            )
            iqr_breach = bool(curr_daily_mean > iqr_upper)
            z_breach = z_score is not None and z_score >= rule.z_threshold
            prop_breach = prop_z is not None and prop_z >= rule.prop_z_threshold
            mad_breach = adv.modified_z_score is not None and adv.modified_z_score >= 2.5
            seasonal_ok = (
                adv.seasonal_z_score is None or adv.seasonal_z_score >= 2.0
            )

        extreme_shift = (
            pct_change is not None
            and (
                (rule.direction == "drop" and pct_change <= rule.pct_threshold * 1.5)
                or (rule.direction == "spike" and pct_change >= rule.pct_threshold * 1.5)
            )
        )
        triggered_methods: list[str] = []
        if z_breach:
            triggered_methods.append("z_score")
        if iqr_breach:
            triggered_methods.append("iqr")
        if prop_breach:
            triggered_methods.append("two_proportion_z")
        for m in adv.triggered_methods:
            if m not in triggered_methods:
                triggered_methods.append(m)
        if extreme_shift:
            triggered_methods.append("extreme_pct_shift")

        stat_confirmed = (
            z_breach
            or iqr_breach
            or prop_breach
            or mad_breach
            or adv.ewma_breach
            or adv.cusum_breach
            or extreme_shift
        )
        gradual_sustained = (
            gradual_magnitude_ok
            and adv.cusum_breach
            and adv.ewma_breach
            and seasonal_ok
        )
        is_anomaly = bool((dir_magnitude_ok and stat_confirmed) or gradual_sustained)

        # Suppress false alarms driven purely by day-of-week seasonality composition
        if (
            is_anomaly
            and adv.seasonality_suppressed
            and pct_change is not None
            and abs(pct_change) < abs(rule.pct_threshold) * 2.0
        ):
            is_anomaly = False

        # Find earliest day in current period breaching directional half-threshold or CUSUM changepoint
        change_start_date: Optional[str] = None
        if is_anomaly:
            curr_series_all = _daily_metric_series(curr_daily, rule.metric)
            for idx_row, val in zip(curr_daily["date"].tolist(), curr_series_all.tolist()):
                if val is None or not np.isfinite(val):
                    continue
                day_pct = safe_pct_change(base_val, float(val))
                if day_pct is None:
                    continue
                if rule.direction == "drop" and day_pct <= rule.pct_threshold * 0.6:
                    change_start_date = str(idx_row)
                    break
                if rule.direction == "spike" and day_pct >= rule.pct_threshold * 0.6:
                    change_start_date = str(idx_row)
                    break
            if adv.cusum_changepoint_date and (
                change_start_date is None or adv.cusum_changepoint_date >= str(curr_daily["date"].iloc[0])
            ):
                change_start_date = adv.cusum_changepoint_date
            if change_start_date is None and len(curr_daily) > 0:
                change_start_date = str(curr_daily["date"].iloc[0])

        status = (
            AnomalyStatus.anomaly_detected if is_anomaly else AnomalyStatus.normal
        )
        pct_str = f"{pct_change:+.1%}" if pct_change is not None else "N/A"
        z_str = f"{z_score:+.2f}" if z_score is not None else "N/A"
        mad_str = (
            f"{adv.modified_z_score:+.2f}" if adv.modified_z_score is not None else "N/A"
        )
        cusum_str = f"{adv.cusum_score:.2f}" if adv.cusum_score is not None else "N/A"
        summary = (
            f"{rule.metric.upper()} {status.value}: baseline={base_val:.4f}, "
            f"current={curr_val:.4f} ({pct_str}), z_score={z_str}, mad_z={mad_str}, "
            f"cusum={cusum_str}, ewma_breach={adv.ewma_breach}, iqr_breach={iqr_breach}"
        )

        return ObservedAnomaly(
            metric=rule.metric,
            anomaly_type=rule.anomaly_type,
            status=status,
            baseline_value=round(base_val, 6),
            current_value=round(curr_val, 6),
            abs_change=round(abs_change, 6),
            pct_change=round(pct_change, 6) if pct_change is not None else None,
            rolling_mean=round(rolling_mean, 6),
            rolling_std=round(rolling_std, 6),
            z_score=round(z_score, 3) if z_score is not None else None,
            proportion_z_score=round(prop_z, 3) if prop_z is not None else None,
            iqr_lower=round(iqr_lower, 6),
            iqr_upper=round(iqr_upper, 6),
            iqr_breach=iqr_breach,
            modified_z_score=adv.modified_z_score,
            ewma_breach=adv.ewma_breach,
            ewma_value=adv.ewma_value,
            cusum_breach=adv.cusum_breach,
            cusum_score=adv.cusum_score,
            cusum_changepoint_date=adv.cusum_changepoint_date,
            seasonal_z_score=adv.seasonal_z_score,
            detection_methods_triggered=triggered_methods if is_anomaly else [],
            sample_size_baseline=int(s_base),
            sample_size_current=int(s_curr),
            baseline_days=n_base_days,
            current_days=n_curr_days,
            change_start_date=change_start_date,
            factual_summary=summary,
        )

    @staticmethod
    def _infer_possible_causes(
        detected: list[ObservedAnomaly],
        base_summary,
        curr_summary,
        base_df: pd.DataFrame,
        curr_df: pd.DataFrame,
    ) -> list[PossibleCause]:
        if not detected:
            return []

        types = {a.anomaly_type for a in detected}
        causes: list[PossibleCause] = []

        # Helper optional deltas
        freq_delta = (
            curr_summary.avg_frequency - base_summary.avg_frequency
            if curr_summary.avg_frequency is not None
            and base_summary.avg_frequency is not None
            else None
        )
        lp_delta = (
            safe_pct_change(base_summary.lp_view_rate, curr_summary.lp_view_rate)
            if curr_summary.lp_view_rate is not None
            and base_summary.lp_view_rate is not None
            else None
        )
        win_delta = (
            safe_pct_change(base_summary.avg_win_rate, curr_summary.avg_win_rate)
            if curr_summary.avg_win_rate is not None
            and base_summary.avg_win_rate is not None
            else None
        )
        cpc_delta = safe_pct_change(base_summary.cpc, curr_summary.cpc)

        # Pattern 1: CTR drop (especially with stable CVR)
        if AnomalyType.ctr_drop in types:
            signals = [
                a.factual_summary for a in detected if a.anomaly_type == AnomalyType.ctr_drop
            ]
            if freq_delta is not None and freq_delta >= 0.8:
                signals.append(
                    f"Impression-weighted frequency rose from {base_summary.avg_frequency:.2f} to {curr_summary.avg_frequency:.2f}"
                )
            causes.append(
                PossibleCause(
                    hypothesis=(
                        "Creative fatigue or audience saturation reducing user engagement (especially if frequency climbed)."
                    ),
                    funnel_stage=FunnelStage.creative,
                    rationale=(
                        "CTR fell significantly relative to baseline; when CVR stays steady, engagement loss before the click often points to ad fatigue or top-funnel placement shift."
                    ),
                    confidence="high" if (freq_delta is not None and freq_delta >= 0.8) else "medium",
                    supporting_signals=signals,
                    missing_checks=[
                        "Check per-creative CTR & frequency curves in dimensional breakdown",
                        "Verify whether country/device traffic mix shifted toward lower-CTR inventory",
                    ],
                )
            )
            causes.append(
                PossibleCause(
                    hypothesis=(
                        "Traffic mix-shift or ranking/pCTR calibration shift serving lower-affinity impressions."
                    ),
                    funnel_stage=FunnelStage.ranking,
                    rationale=(
                        "A shift in inventory mix (country/device/placement) or upstream pCTR calibration can alter blended CTR without true creative degradation."
                    ),
                    confidence="medium",
                    supporting_signals=signals,
                    missing_checks=[
                        "Run Kitagawa rate-vs-mix decomposition across country and device",
                        "Inspect placement/slot logs and pCTR vs actual CTR calibration",
                    ],
                )
            )

        # Pattern 2: CVR drop (and downstream CPA spike / ROAS drop)
        if AnomalyType.cvr_drop in types:
            signals = [
                a.factual_summary for a in detected if a.anomaly_type == AnomalyType.cvr_drop
            ]
            if lp_delta is not None and lp_delta <= -0.15:
                signals.append(
                    f"Landing-page view rate dropped {lp_delta:.1%} ({base_summary.lp_view_rate:.3f} -> {curr_summary.lp_view_rate:.3f})"
                )
            causes.append(
                PossibleCause(
                    hypothesis=(
                        "Post-click landing page latency/broken funnel or conversion pixel/SDK attribution loss."
                    ),
                    funnel_stage=FunnelStage.post_click_lp,
                    rationale=(
                        "Post-click CVR fell markedly; when CTR holds steady, bottlenecks usually occur after the click (page load, checkout error, or tracking/attribution failure)."
                    ),
                    confidence="high" if (lp_delta is not None and lp_delta <= -0.15) else "medium",
                    supporting_signals=signals,
                    missing_checks=[
                        "Verify landing page load times & HTTP status by device/OS",
                        "Audit conversion pixel / MMP postback events and attribution window delay",
                    ],
                )
            )
            causes.append(
                PossibleCause(
                    hypothesis=(
                        "pCVR ranking miscalibration or lower-intent traffic expansion (Recall/Pre-ranking)."
                    ),
                    funnel_stage=FunnelStage.pre_ranking,
                    rationale=(
                        "Broader audience expansion or stale pCVR prediction can attract clicks that do not convert."
                    ),
                    confidence="low",
                    supporting_signals=signals,
                    missing_checks=[
                        "Inspect audience targeting changes and pCVR calibration by OS/ad group"
                    ],
                )
            )

        # Pattern 3: Spend spike / CPA spike / ROAS drop driven by CPC/auction pressure
        if (
            AnomalyType.spend_spike in types
            or AnomalyType.cpa_spike in types
            or AnomalyType.roas_drop in types
        ):
            signals = [
                a.factual_summary
                for a in detected
                if a.anomaly_type
                in {AnomalyType.spend_spike, AnomalyType.cpa_spike, AnomalyType.roas_drop}
            ]
            if cpc_delta is not None and cpc_delta >= 0.15:
                signals.append(
                    f"CPC increased {cpc_delta:+.1%} ({base_summary.cpc:.3f} -> {curr_summary.cpc:.3f})"
                )
            if win_delta is not None and win_delta <= -0.15:
                signals.append(
                    f"Auction win rate fell {win_delta:+.1%} ({base_summary.avg_win_rate:.3f} -> {curr_summary.avg_win_rate:.3f})"
                )
            causes.append(
                PossibleCause(
                    hypothesis=(
                        "Heightened auction competition or aggressive bidding/pacing escalation driving up clearing CPM/CPC."
                    ),
                    funnel_stage=FunnelStage.bidding_pacing,
                    rationale=(
                        "Rising CPC/Spend alongside falling win rate or elevated bid levels indicates tighter auction clearing prices or over-aggressive pacing."
                    ),
                    confidence=(
                        "high"
                        if (cpc_delta is not None and cpc_delta >= 0.15)
                        else "medium"
                    ),
                    supporting_signals=signals,
                    missing_checks=[
                        "Review bid strategy edits, budget caps, and auction clearing price trends",
                        "Isolate whether CPA/ROAS shift stems from CPC inflation or CVR degradation",
                    ],
                )
            )

        # Pattern 4: Impressions drop
        if AnomalyType.impressions_drop in types:
            signals = [
                a.factual_summary
                for a in detected
                if a.anomaly_type == AnomalyType.impressions_drop
            ]
            if win_delta is not None and win_delta <= -0.15:
                signals.append(
                    f"Auction win rate declined {win_delta:+.1%} ({base_summary.avg_win_rate:.3f} -> {curr_summary.avg_win_rate:.3f})"
                )
            causes.append(
                PossibleCause(
                    hypothesis=(
                        "Upstream Recall/Targeting narrowing, budget/bid competitiveness loss, or Reranking/Mixing suppression."
                    ),
                    funnel_stage=FunnelStage.recall,
                    rationale=(
                        "Sharp impression contraction with relatively stable CTR/CVR usually reflects reduced auction eligibility, tighter targeting/policy filters, or uncompetitive eCPM."
                    ),
                    confidence="high" if (win_delta is not None and win_delta <= -0.15) else "medium",
                    supporting_signals=signals,
                    missing_checks=[
                        "Check ad group level delivery drops, policy rejections, and bid floor constraints",
                        "Verify budget pacing caps and audience/geo targeting settings",
                    ],
                )
            )

        return causes
