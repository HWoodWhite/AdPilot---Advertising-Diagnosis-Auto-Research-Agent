"""CriticAgent: Independent epistemic, numeric-grounding, and experiment-rigor auditor with revision."""

from __future__ import annotations

import re
import time
from typing import Optional

from adpilot.agent.validator import (
    PROHIBITED_CLAIM_PATTERNS,
    _collect_grounded_numbers,
    validate_and_repair_report,
)
from adpilot.observability.tracer import ActiveTrace
from adpilot.schemas.report import AgentMessage, CriticReview, DiagnosisReport


class CriticAgent:
    """Audits draft DiagnosisReport across 4 axes and drives bounded revision when issues exist."""

    role_name = "CriticAgent"

    def review(self, state: dict, trace: ActiveTrace) -> dict:
        t0 = time.perf_counter()
        revision_round = int(state.get("revision_round", 0))
        messages = list(state.get("agent_messages", []))

        with trace.span(
            name="critic_audit",
            span_type="critic",
            agent_role=self.role_name,
            input_summary=f"revision_round={revision_round}",
        ) as sp:
            draft = self._build_draft_report(state)
            issues: list[str] = []

            # 1. Epistemic Integrity
            epistemic_score = 1.0
            if draft.verified_root_cause is not None or (
                draft.anomaly_report and draft.anomaly_report.verified_root_cause is not None
            ):
                epistemic_score = 0.0
                issues.append("Unverified root cause assertion detected.")

            for pat, _ in PROHIBITED_CLAIM_PATTERNS:
                if pat.search(draft.executive_summary) or any(
                    pat.search(f) for f in draft.observed_facts
                ):
                    epistemic_score = 0.0
                    issues.append(f"Prohibited absolute/ROI overclaim detected: {pat.pattern}")
                    break

            # 2. Numeric Grounding (strict in LLM mode)
            numeric_score = 1.0
            if draft.mode == "llm" and draft.metric_summary is not None:
                allowed = _collect_grounded_numbers(draft)
                cited = re.findall(r"([+-]?\d+(?:\.\d+)?)\s*%", draft.executive_summary)
                ungrounded = [
                    s + "%"
                    for s in cited
                    if not any(abs(abs(float(s)) - ref) <= 0.6 for ref in allowed)
                ]
                if ungrounded:
                    numeric_score = 0.0
                    issues.append(f"Ungrounded percentages in LLM summary: {ungrounded}")

            # 3. Evidence Coverage
            evidence_score = 1.0
            if draft.intent in {"diagnosis", "research_request"}:
                if not draft.observed_facts:
                    evidence_score -= 0.5
                    issues.append("Missing deterministic observed_facts.")
                if draft.knowledge_available and not draft.citations:
                    evidence_score -= 0.25
                    issues.append("Missing KB citations when knowledge_available=True.")
                if not draft.knowledge_available and not draft.knowledge_abstention_reason:
                    evidence_score -= 0.25
                    issues.append("Missing abstention_reason when knowledge_available=False.")

            # 4. Experiment Rigor
            rigor_score = 1.0
            if (
                draft.intent in {"diagnosis", "research_request"}
                and draft.anomaly_report
                and draft.anomaly_report.detected_anomalies
            ):
                if not draft.auto_research_plans:
                    rigor_score = 0.0
                    issues.append("Anomalies detected without Auto Research experiment plans.")
                elif any(not p.non_guarantee_disclaimer for p in draft.auto_research_plans):
                    rigor_score = 0.5
                    issues.append("Experiment plan missing non-guarantee disclaimer.")

            approved = len(issues) == 0
            scores = {
                "epistemic_integrity": round(max(0.0, epistemic_score), 3),
                "numeric_grounding": round(max(0.0, numeric_score), 3),
                "evidence_coverage": round(max(0.0, evidence_score), 3),
                "experiment_rigor": round(max(0.0, rigor_score), 3),
            }
            overall = round(sum(scores.values()) / len(scores), 3)
            scores["overall"] = overall
            trace.scores.update(scores)

            critique_msg = (
                f"Approved (overall={overall:.2f}) after {revision_round} revision(s)."
                if approved
                else f"Revision required ({len(issues)} issue(s): {'; '.join(issues)})"
            )
            review_obj = CriticReview(
                approved=approved,
                revision_round=revision_round,
                issues_found=issues,
                scores=scores,
                critique_summary=critique_msg,
            )
            sp["output_summary"] = critique_msg

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        messages.append(
            AgentMessage(
                step=len(messages) + 1,
                from_agent=self.role_name,
                to_agent="SupervisorRouter" if approved else "CriticRevision",
                stage="critic_review",
                summary=critique_msg,
                latency_ms=elapsed,
            )
        )
        return {
            "critic_review": review_obj,
            "agent_messages": messages,
        }

    def revise(self, state: dict, trace: ActiveTrace) -> dict:
        t0 = time.perf_counter()
        messages = list(state.get("agent_messages", []))
        revision_round = int(state.get("revision_round", 0)) + 1

        with trace.span(
            name="critic_revision_repair",
            span_type="critic",
            agent_role=self.role_name,
            input_summary=f"repairing round {revision_round}",
        ) as sp:
            draft = self._build_draft_report(state)
            repaired = validate_and_repair_report(
                draft,
                deterministic_fallback_summary=state.get("deterministic_summary", ""),
            )
            sp["output_summary"] = (
                f"repaired={repaired.repair_applied}, notes={len(repaired.repair_notes)}"
            )

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        messages.append(
            AgentMessage(
                step=len(messages) + 1,
                from_agent="CriticRevision",
                to_agent=self.role_name,
                stage="revision_repair",
                summary=sp["output_summary"],
                latency_ms=elapsed,
            )
        )
        return {
            "executive_summary": repaired.executive_summary,
            "observed_facts": repaired.observed_facts,
            "verified_root_cause": None,
            "anomaly_report": repaired.anomaly_report,
            "repair_applied": repaired.repair_applied,
            "repair_notes": repaired.repair_notes,
            "revision_round": revision_round,
            "agent_messages": messages,
        }

    @staticmethod
    def _build_draft_report(state: dict) -> DiagnosisReport:
        parsed = state["parsed_intent"]
        rag = state.get("retrieval_result")
        lit = state.get("literature_result")
        elapsed_ms = round((time.perf_counter() - state["started_at"]) * 1000.0, 2)
        return DiagnosisReport(
            query=state["query"],
            language=parsed.language,
            mode=state.get("mode", "deterministic"),
            intent=parsed.intent,
            scope=state.get("scope", "ALL_CAMPAIGNS"),
            executive_summary=state.get("executive_summary", ""),
            observed_facts=state.get("observed_facts", []),
            metric_summary=state.get("metric_summary"),
            period_comparison=state.get("period_comparison"),
            anomaly_report=state.get("anomaly_report"),
            dimension_breakdowns=state.get("dimension_breakdowns", []),
            hypotheses=state.get("hypotheses", []),
            verified_root_cause=state.get("verified_root_cause"),
            needs_verification=state.get("needs_verification", []),
            knowledge_available=rag.has_sufficient_knowledge if rag else True,
            knowledge_abstention_reason=rag.abstention_reason if rag else None,
            citations=rag.citations if rag else [],
            literature_references=lit.papers if lit else [],
            auto_research_plans=state.get("auto_research_plans", []),
            tool_traces=state.get("tool_traces", []),
            agent_messages=state.get("agent_messages", []),
            data_quality_warnings=list(state.get("data_quality_warnings", [])),
            validation_passed=True,
            repair_applied=state.get("repair_applied", False),
            repair_notes=state.get("repair_notes", []),
            latency_ms=elapsed_ms,
        )
