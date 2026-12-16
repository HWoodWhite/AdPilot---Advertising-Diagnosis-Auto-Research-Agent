"""AnalystAgent: Deterministic data querying, anomaly detection, and Kitagawa breakdown."""

from __future__ import annotations

import time
from typing import Literal

from adpilot.observability.tracer import ActiveTrace
from adpilot.schemas.anomaly import AnomalyType
from adpilot.schemas.metrics import DimensionBreakdownResult
from adpilot.schemas.report import AgentMessage
from adpilot.tools.registry import AdToolRegistry


class AnalystAgent:
    """Executes deterministic analytics, statistical anomaly detection, and Mix-Shift slicing."""

    role_name = "AnalystAgent"

    def __init__(self, tools: AdToolRegistry) -> None:
        self.tools = tools

    def run_metrics(self, state: dict, trace: ActiveTrace) -> dict:
        t0 = time.perf_counter()
        parsed = state["parsed_intent"]
        traces = list(state.get("tool_traces", []))
        messages = list(state.get("agent_messages", []))

        with trace.span(
            name="analyst_metric_query",
            span_type="agent",
            agent_role=self.role_name,
            input_summary=f"scope={state['scope']}",
        ) as sp:
            q_out, q_trace = self.tools.query_campaign_metrics(
                {
                    "campaign_id": parsed.campaign_id,
                    "country": parsed.country,
                    "device": parsed.device,
                    "date_start": parsed.date_start,
                    "date_end": parsed.date_end,
                    "group_by": ["campaign_id"] if not parsed.campaign_id else [],
                },
                node_name="analyst_agent",
                step_order=len(traces) + 1,
            )
            traces.append(q_trace)
            sp["output_summary"] = q_trace.summary

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        next_target = (
            "CriticAgent" if parsed.intent == "metric_query" else "ResearcherAgent"
        )
        messages.append(
            AgentMessage(
                step=len(messages) + 1,
                from_agent=self.role_name,
                to_agent=next_target,
                stage="metric_query",
                summary=q_trace.summary,
                latency_ms=elapsed,
            )
        )
        return {
            "metric_summary": q_out.summary,
            "grouped_rows": q_out.grouped_rows,
            "tool_traces": traces,
            "agent_messages": messages,
        }

    def run_diagnosis_analysis(self, state: dict, trace: ActiveTrace) -> dict:
        t0 = time.perf_counter()
        parsed = state["parsed_intent"]
        traces = list(state.get("tool_traces", []))
        messages = list(state.get("agent_messages", []))

        with trace.span(
            name="analyst_full_pipeline",
            span_type="agent",
            agent_role=self.role_name,
            input_summary=f"scope={state['scope']}",
        ) as sp:
            q_out, q_trace = self.tools.query_campaign_metrics(
                {
                    "campaign_id": parsed.campaign_id,
                    "country": parsed.country,
                    "device": parsed.device,
                    "date_start": parsed.date_start,
                    "date_end": parsed.date_end,
                    "group_by": ["campaign_id"] if not parsed.campaign_id else [],
                },
                node_name="analyst_agent",
                step_order=len(traces) + 1,
            )
            traces.append(q_trace)

            a_out, a_trace = self.tools.detect_anomalies(
                {
                    "campaign_id": parsed.campaign_id,
                    "country": parsed.country,
                    "device": parsed.device,
                    "reference_end_date": parsed.date_end,
                },
                node_name="analyst_agent",
                step_order=len(traces) + 1,
            )
            traces.append(a_trace)
            report = a_out.report

            period_comp = None
            if report.baseline_start and report.current_start:
                c_out, c_trace = self.tools.compare_periods(
                    {
                        "campaign_id": parsed.campaign_id,
                        "country": parsed.country,
                        "device": parsed.device,
                        "baseline_start": report.baseline_start,
                        "baseline_end": report.baseline_end,
                        "current_start": report.current_start,
                        "current_end": report.current_end,
                    },
                    node_name="analyst_agent",
                    step_order=len(traces) + 1,
                )
                traces.append(c_trace)
                period_comp = c_out.comparison

            breakdowns: list[DimensionBreakdownResult] = []
            if report.baseline_start and report.current_start:
                detected_types = {a.anomaly_type for a in report.detected_anomalies}
                target_metric: Literal[
                    "ctr", "cvr", "cpa", "roas", "impressions", "spend"
                ] = "ctr"
                if AnomalyType.cvr_drop in detected_types:
                    target_metric = "cvr"
                elif AnomalyType.ctr_drop in detected_types:
                    target_metric = "ctr"
                elif AnomalyType.cpa_spike in detected_types:
                    target_metric = "cpa"
                elif AnomalyType.roas_drop in detected_types:
                    target_metric = "roas"
                elif AnomalyType.impressions_drop in detected_types:
                    target_metric = "impressions"
                elif AnomalyType.spend_spike in detected_types:
                    target_metric = "spend"
                elif parsed.focus_metrics:
                    for fm in parsed.focus_metrics:
                        if fm in {"ctr", "cvr", "cpa", "roas", "impressions", "spend"}:
                            target_metric = fm  # type: ignore[assignment]
                            break

                dims: list[Literal["country", "device", "creative_id", "ad_group_id"]] = [
                    "country",
                    "device",
                    "creative_id",
                    "ad_group_id",
                ]
                for dim in dims:
                    bd_out, bd_trace = self.tools.analyze_dimension_breakdown(
                        {
                            "campaign_id": parsed.campaign_id,
                            "dimension": dim,
                            "metric": target_metric,
                            "baseline_start": report.baseline_start,
                            "baseline_end": report.baseline_end,
                            "current_start": report.current_start,
                            "current_end": report.current_end,
                        },
                        node_name="analyst_agent",
                        step_order=len(traces) + 1,
                    )
                    traces.append(bd_trace)
                    breakdowns.append(bd_out.breakdown)

            mix_hits = [
                b.dimension
                for b in breakdowns
                if b.simpsons_paradox_suspected or b.mix_shift_detected
            ]
            sp["output_summary"] = (
                f"anomalies={[a.anomaly_type.value for a in report.detected_anomalies]}, "
                f"insufficient={len(report.insufficient_evidence_metrics)}, mix_shift={mix_hits}"
            )

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        messages.append(
            AgentMessage(
                step=len(messages) + 1,
                from_agent=self.role_name,
                to_agent="ResearcherAgent",
                stage="anomaly_and_breakdown",
                summary=sp["output_summary"],
                latency_ms=elapsed,
            )
        )
        return {
            "metric_summary": q_out.summary,
            "grouped_rows": q_out.grouped_rows,
            "anomaly_report": report,
            "period_comparison": period_comp,
            "dimension_breakdowns": breakdowns,
            "tool_traces": traces,
            "agent_messages": messages,
        }
