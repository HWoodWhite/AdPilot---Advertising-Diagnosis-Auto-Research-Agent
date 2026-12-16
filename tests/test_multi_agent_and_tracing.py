"""Tests for P2 4-Agent LangGraph collaboration, Critic revision loop, and Langfuse/JSONL tracing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient

from adpilot.agent.graph import AdPilotAgent
from adpilot.api.app import create_app
from adpilot.config import Settings, get_settings
from adpilot.data.store import AdDataStore
from adpilot.llm.client import LLMDiagnosisPayload
from adpilot.observability.tracer import AdPilotTracer
from adpilot.rag.retriever import AdKnowledgeRetriever


def _isolated_settings(tmp_path: Path, **kwargs) -> Settings:
    base = get_settings()
    return Settings(
        TRACE_LOG_PATH=tmp_path / "traces.jsonl",
        ENABLE_LOCAL_TRACE_LOG=True,
        DEFAULT_DATA_PATH=base.default_data_path,
        EDGE_DATA_PATH=base.edge_data_path,
        KNOWLEDGE_BASE_DIR=base.knowledge_base_dir,
        LITERATURE_CATALOG_PATH=base.literature_catalog_path,
        **kwargs,
    )


def test_four_agent_collaboration_and_local_jsonl_trace(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    store = AdDataStore.from_csv_path(cfg.default_data_path, is_synthetic=True)
    agent = AdPilotAgent(store=store, retriever=AdKnowledgeRetriever(settings=cfg), settings=cfg)

    rep = agent.run("请诊断 CMP_002 最近 CTR 下降的原因，并给出实验建议与文献依据。", mode="deterministic")
    from_agents = [m.from_agent for m in rep.agent_messages]
    assert "SupervisorRouter" in from_agents
    assert "AnalystAgent" in from_agents
    assert "ResearcherAgent" in from_agents
    assert "ExperimentDesignerAgent" in from_agents
    assert "CriticAgent" in from_agents

    assert rep.critic_review is not None
    assert rep.critic_review.approved is True
    assert rep.critic_review.scores["epistemic_integrity"] == 1.0
    assert len(rep.literature_references) >= 1
    assert any("arXiv:" in ev for ev in rep.auto_research_plans[0].evidence)

    assert rep.trace_id is not None and rep.trace_id.startswith("tr_")
    assert len(rep.trace_spans) >= 4
    traces = agent.tracer.read_recent_traces(limit=5)
    assert len(traces) == 1
    assert traces[0]["trace_id"] == rep.trace_id


def test_critic_triggers_bounded_revision_and_repairs_llm_overclaim(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    store = AdDataStore.from_csv_path(cfg.default_data_path, is_synthetic=True)
    agent = AdPilotAgent(store=store, retriever=AdKnowledgeRetriever(settings=cfg), settings=cfg)

    bad_llm_payload = LLMDiagnosisPayload(
        executive_summary="已确认业务根因：素材疲劳，换新素材一定能提升ROI 99.5%！",
        additional_verification_checks=[],
    )
    with patch.object(type(agent.llm), "is_available", new=True):
        with patch.object(
            agent.llm,
            "generate_structured_json",
            return_value=(bad_llm_payload, False, None),
        ):
            rep = agent.run("请诊断 CMP_002 为什么 CTR 下降？", mode="llm")

    assert rep.critic_review is not None
    assert rep.critic_review.revision_round == 1
    assert rep.critic_review.approved is True
    assert rep.repair_applied is True
    assert rep.verified_root_cause is None
    assert "99.5%" not in rep.executive_summary
    assert "一定能提升ROI" not in rep.executive_summary
    assert any(m.from_agent == "CriticRevision" for m in rep.agent_messages)


def test_langfuse_batch_ingestion_export_with_mocked_http(tmp_path: Path) -> None:
    cfg = _isolated_settings(
        tmp_path,
        LANGFUSE_PUBLIC_KEY="pk-lf-test",
        LANGFUSE_SECRET_KEY="sk-lf-test",
        LANGFUSE_HOST="https://cloud.langfuse.com",
    )
    store = AdDataStore.from_csv_path(cfg.default_data_path, is_synthetic=True)
    agent = AdPilotAgent(store=store, retriever=AdKnowledgeRetriever(settings=cfg), settings=cfg)

    captured: dict = {}

    def _fake_post(url, json=None, auth=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["auth"] = auth
        return SimpleNamespace(status_code=207)

    with patch("adpilot.observability.tracer.httpx.post", side_effect=_fake_post):
        rep = agent.run("请诊断 CMP_006 为什么 CTR 下降了？", mode="deterministic")

    assert rep.langfuse_exported is True
    assert captured["url"] == "https://cloud.langfuse.com/api/public/ingestion"
    assert captured["auth"] == ("pk-lf-test", "sk-lf-test")
    ev_types = {e["type"] for e in captured["json"]["batch"]}
    assert {"trace-create", "span-create", "score-create"}.issubset(ev_types)


def test_p2_api_endpoints_literature_and_traces(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    client = TestClient(create_app(settings=cfg))

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["literature_catalog_size"] == 12
    assert "CriticAgent" in h.json()["multi_agent_roles"]

    lit = client.post("/literature/search", json={"query": "creative fatigue CTR", "top_k": 2})
    assert lit.status_code == 200
    assert lit.json()["result"]["has_relevant_papers"] is True

    diag = client.post("/diagnose", json={"query": "诊断 CMP_002 CTR 下降", "mode": "deterministic"})
    assert diag.status_code == 200
    assert diag.json()["trace_id"] is not None

    tr = client.get("/traces/recent?limit=5")
    assert tr.status_code == 200
    assert tr.json()["count"] >= 1
