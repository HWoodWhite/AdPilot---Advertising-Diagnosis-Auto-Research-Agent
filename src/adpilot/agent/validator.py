"""Evidence validation & epistemic guard preventing hallucinated metrics or unverified root-cause claims."""

from __future__ import annotations

import re
from adpilot.schemas.report import DiagnosisReport

PROHIBITED_CLAIM_PATTERNS: list[tuple[re.Pattern, str]] = [
    (
        re.compile(r"(一定能够?|必然|保证|100%)\s*(提升|提高|改善)?\s*ROI", re.IGNORECASE),
        "有待通过受控实验进一步验证（不保证提升 ROI）",
    ),
    (
        re.compile(r"guaranteed?\s+(?:to\s+)?(?:improve|lift|increase)\s+roi", re.IGNORECASE),
        "subject to controlled experiment verification (no ROI lift guaranteed)",
    ),
    (
        re.compile(r"(已确认|完全确定)的?(业务)?根因[是为：:]", re.IGNORECASE),
        "基于观测数据的候选可能原因：",
    ),
    (
        re.compile(r"verified\s+root\s+cause\s+is", re.IGNORECASE),
        "observational candidate hypothesis is",
    ),
]


def validate_and_repair_report(
    report: DiagnosisReport,
    deterministic_fallback_summary: str,
) -> DiagnosisReport:
    """Enforce epistemic honesty, schema integrity, and numeric grounding on DiagnosisReport."""
    repairs: list[str] = list(report.repair_notes)
    repair_applied = report.repair_applied

    # 1. Enforce strict epistemic rule: observational diagnosis cannot certify root cause
    if report.verified_root_cause is not None:
        repairs.append(
            f"Stripped unverified root-cause assertion ('{report.verified_root_cause}') and forced verified_root_cause=None."
        )
        report.verified_root_cause = None
        repair_applied = True

    if report.anomaly_report and report.anomaly_report.verified_root_cause is not None:
        report.anomaly_report.verified_root_cause = None
        report.anomaly_report.verification_status = "unverified_observational_only"
        repairs.append("Enforced anomaly_report.verified_root_cause=None.")
        repair_applied = True

    # 2. Scan and sanitize prohibited absolute/ROI guarantee phrases
    cleaned_summary = report.executive_summary
    for pat, replacement in PROHIBITED_CLAIM_PATTERNS:
        if pat.search(cleaned_summary):
            cleaned_summary = pat.sub(replacement, cleaned_summary)
            repairs.append(f"Sanitized prohibited overclaim matching '{pat.pattern}'.")
            repair_applied = True
    report.executive_summary = cleaned_summary

    cleaned_facts: list[str] = []
    for fact in report.observed_facts:
        f_clean = fact
        for pat, replacement in PROHIBITED_CLAIM_PATTERNS:
            if pat.search(f_clean):
                f_clean = pat.sub(replacement, f_clean)
                repair_applied = True
        cleaned_facts.append(f_clean)
    report.observed_facts = cleaned_facts

    # 3. Numeric grounding check in LLM mode: verify percentages mentioned in summary appear in tool outputs
    if report.mode == "llm" and report.metric_summary is not None:
        allowed_pcts = _collect_grounded_numbers(report)
        cited_pcts = re.findall(r"([+-]?\d+(?:\.\d+)?)\s*%", report.executive_summary)
        ungrounded = []
        for num_str in cited_pcts:
            val = abs(float(num_str))
            if not any(abs(val - ref) <= 0.6 for ref in allowed_pcts):
                ungrounded.append(num_str + "%")
        if ungrounded:
            repairs.append(
                f"LLM summary cited ungrounded percentage(s) {ungrounded}; repaired with deterministic grounded summary."
            )
            report.executive_summary = deterministic_fallback_summary
            repair_applied = True

    # 4. Re-validate full Pydantic model
    validated = DiagnosisReport.model_validate(
        report.model_copy(
            update={
                "validation_passed": True,
                "repair_applied": repair_applied,
                "repair_notes": repairs,
            }
        ).model_dump()
    )
    return validated


def _collect_grounded_numbers(report: DiagnosisReport) -> list[float]:
    nums: list[float] = []
    ms = report.metric_summary
    if ms:
        for rate in [ms.ctr, ms.cvr, ms.lp_view_rate, ms.avg_win_rate]:
            if rate is not None:
                nums.append(rate * 100.0)
    if report.anomaly_report:
        for obs in report.anomaly_report.observations:
            if obs.pct_change is not None:
                nums.append(abs(obs.pct_change) * 100.0)
            if obs.baseline_value is not None and obs.metric in {"ctr", "cvr"}:
                nums.append(obs.baseline_value * 100.0)
            if obs.current_value is not None and obs.metric in {"ctr", "cvr"}:
                nums.append(obs.current_value * 100.0)
    for bd in report.dimension_breakdowns:
        if bd.mix_share_of_change is not None:
            nums.append(bd.mix_share_of_change * 100.0)
    if report.period_comparison:
        for v in report.period_comparison.pct_deltas.values():
            if v is not None:
                nums.append(abs(v) * 100.0)
    return nums
