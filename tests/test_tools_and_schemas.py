"""Tests for Pydantic tool schemas, validation errors, and read-only store immutability."""

from __future__ import annotations

import pytest

from adpilot.config import get_settings
from adpilot.data.store import AdDataStore
from adpilot.rag.retriever import AdKnowledgeRetriever
from adpilot.tools.registry import AdToolRegistry


@pytest.fixture(scope="module")
def registry() -> AdToolRegistry:
    store = AdDataStore.from_csv_path(get_settings().default_data_path, is_synthetic=True)
    retriever = AdKnowledgeRetriever()
    return AdToolRegistry(store=store, retriever=retriever)


def test_tool_schema_validation_rejects_invalid_inputs(registry: AdToolRegistry) -> None:
    with pytest.raises(ValueError, match="baseline_start must be <= baseline_end"):
        registry.compare_periods(
            {
                "campaign_id": "CMP_001",
                "baseline_start": "2026-10-10",
                "baseline_end": "2026-10-01",
                "current_start": "2026-10-11",
                "current_end": "2026-10-15",
            }
        )

    with pytest.raises(ValueError):
        registry.retrieve_ad_knowledge({"query": "x", "top_k": 50})

    with pytest.raises(ValueError):
        registry.analyze_dimension_breakdown(
            {
                "campaign_id": "CMP_001",
                "dimension": "invalid_col",
                "metric": "ctr",
                "baseline_start": "2026-09-01",
                "baseline_end": "2026-09-30",
                "current_start": "2026-10-01",
                "current_end": "2026-10-07",
            }
        )


def test_all_six_tools_execute_read_only_without_mutating_store(registry: AdToolRegistry) -> None:
    before_df = registry.store.get_dataframe()

    q_out, q_trace = registry.query_campaign_metrics(
        {"campaign_id": "CMP_002", "group_by": ["creative_id"]}
    )
    assert q_trace.success is True
    assert len(q_out.grouped_rows) == 2

    c_out, c_trace = registry.compare_periods(
        {
            "campaign_id": "CMP_002",
            "baseline_start": "2026-09-09",
            "baseline_end": "2026-10-08",
            "current_start": "2026-10-09",
            "current_end": "2026-10-15",
        }
    )
    assert c_trace.success is True
    assert c_out.comparison.pct_deltas["ctr"] is not None

    a_out, a_trace = registry.detect_anomalies({"campaign_id": "CMP_002"})
    assert a_trace.success is True
    assert len(a_out.report.detected_anomalies) >= 1

    b_out, b_trace = registry.analyze_dimension_breakdown(
        {
            "campaign_id": "CMP_002",
            "dimension": "creative_id",
            "metric": "ctr",
            "baseline_start": "2026-09-09",
            "baseline_end": "2026-10-08",
            "current_start": "2026-10-09",
            "current_end": "2026-10-15",
        }
    )
    assert b_trace.success is True
    assert b_out.breakdown.top_contributors[0].segment_value == "CR_002_A"

    k_out, k_trace = registry.retrieve_ad_knowledge({"query": "素材疲劳 CTR下降", "top_k": 2})
    assert k_trace.success is True
    assert k_out.retrieval.has_sufficient_knowledge is True

    p_out, p_trace = registry.generate_experiment_plan(
        {
            "campaign_id": "CMP_002",
            "anomaly_report": a_out.report.model_dump(),
            "metric_summary": q_out.summary.model_dump(),
            "breakdowns": [b_out.breakdown.model_dump()],
            "language": "zh",
        }
    )
    assert p_trace.success is True
    assert len(p_out.plans) >= 1

    after_df = registry.store.get_dataframe()
    assert before_df.equals(after_df)
