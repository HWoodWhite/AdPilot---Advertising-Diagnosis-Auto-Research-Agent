"""ExperimentDesignerAgent: Generates A/B test plans with MDE/Power sample sizes & literature citations."""

from __future__ import annotations

import time
from typing import Optional

from adpilot.observability.tracer import ActiveTrace
from adpilot.schemas.anomaly import AnomalyReport
from adpilot.schemas.metrics import DimensionBreakdownResult, MetricSummary
from adpilot.schemas.rag import LiteratureSearchResult
from adpilot.schemas.report import AgentMessage, ExperimentPlan
from adpilot.tools.registry import AdToolRegistry


class ExperimentDesignerAgent:
    """Designs falsifiable A/B tests backed by deterministic Power/MDE & verified literature."""

    role_name = "ExperimentDesignerAgent"

    def __init__(self, tools: AdToolRegistry) -> None:
        self.tools = tools

    def run(self, state: dict, trace: ActiveTrace) -> dict:
        t0 = time.perf_counter()
        parsed = state["parsed_intent"]
        ms: Optional[MetricSummary] = state.get("metric_summary")
        report: Optional[AnomalyReport] = state.get("anomaly_report")
        breakdowns: list[DimensionBreakdownResult] = state.get(
            "dimension_breakdowns", []
        )
        lit_res: Optional[LiteratureSearchResult] = state.get("literature_result")
        traces = list(state.get("tool_traces", []))
        messages = list(state.get("agent_messages", []))

        if ms is None or report is None:
            return {"auto_research_plans": []}

        with trace.span(
            name="experiment_designer_planning",
            span_type="agent",
            agent_role=self.role_name,
            input_summary=f"detected_anomalies={len(report.detected_anomalies)}",
        ) as sp:
            p_out, p_trace = self.tools.generate_experiment_plan(
                {
                    "campaign_id": parsed.campaign_id,
                    "anomaly_report": report.model_dump(),
                    "metric_summary": ms.model_dump(),
                    "breakdowns": [b.model_dump() for b in breakdowns],
                    "language": parsed.language,
                    "relative_mde": 0.10,
                },
                node_name="experiment_designer_agent",
                step_order=len(traces) + 1,
            )
            traces.append(p_trace)
            plans: list[ExperimentPlan] = list(p_out.plans)

            # Enrich each experiment plan with matched verified ArXiv citations when relevant
            if lit_res and lit_res.papers:
                for plan in plans:
                    stage_val = plan.funnel_stage.value
                    matched = [
                        p
                        for p in lit_res.papers
                        if stage_val in p.funnel_stages or "ab_testing" in p.funnel_stages
                    ]
                    if not matched:
                        matched = lit_res.papers[:1]
                    for p in matched[:2]:
                        first_author = p.authors[0] if p.authors else "ArXiv"
                        cite_line = (
                            f"[Literature] {first_author} et al. ({p.year}), "
                            f"arXiv:{p.arxiv_id} — {p.title} ({p.url})"
                        )
                        if cite_line not in plan.evidence:
                            plan.evidence.append(cite_line)

            sp["output_summary"] = f"plans={len(plans)}"

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        messages.append(
            AgentMessage(
                step=len(messages) + 1,
                from_agent=self.role_name,
                to_agent="CriticAgent",
                stage="experiment_design",
                summary=f"Designed {len(plans)} A/B experiment plan(s) with Power/MDE estimates",
                latency_ms=elapsed,
            )
        )
        return {
            "auto_research_plans": plans,
            "tool_traces": traces,
            "agent_messages": messages,
        }
