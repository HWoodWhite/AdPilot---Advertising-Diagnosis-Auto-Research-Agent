"""End-to-end tests for LangGraph AdPilotAgent, Validate/Repair guard, and LLM mocking."""

from __future__ import annotations

from unittest.mock import patch
import pytest

from adpilot.agent.graph import AdPilotAgent
from adpilot.agent.validator import validate_and_repair_report
from adpilot.config import get_settings
from adpilot.data.store import AdDataStore
from adpilot.llm.client import LLMDiagnosisPayload
from adpilot.rag.retriever import AdKnowledgeRetriever
from adpilot.reporting.markdown import render_markdown_report


@pytest.fixture(scope="module")
def agent() -> AdPilotAgent:
    store = AdDataStore.from_csv_path(get_settings().default_data_path, is_synthetic=True)
    retriever = AdKnowledgeRetriever()
    return AdPilotAgent(store=store, retriever=retriever)


def test_agent_deterministic_diagnosis_ctr_drop(agent: AdPilotAgent) -> None:
    rep = agent.run("请诊断 CMP_002 最近 CTR 下降的原因，并给出实验建议。", mode="deterministic")
    assert rep.mode == "deterministic"
    assert rep.language == "zh"
    assert rep.intent == "diagnosis"
    assert rep.verified_root_cause is None
    assert rep.validation_passed is True
    assert len(rep.tool_traces) >= 5
    assert rep.anomaly_report is not None
    assert len(rep.anomaly_report.detected_anomalies) >= 1
    assert len(rep.auto_research_plans) >= 1
    assert len(rep.citations) >= 1

    md = render_markdown_report(rep)
    assert "AdPilot" in md
    assert "verified_root_cause" in md


def test_agent_english_diagnosis_cvr_drop(agent: AdPilotAgent) -> None:
    rep = agent.run("Why did CVR drop and CPA spike in CMP_003? Propose an A/B test.", mode="deterministic")
    assert rep.language == "en"
    assert rep.verified_root_cause is None
    assert any(a.anomaly_type.value == "cvr_drop" for a in rep.anomaly_report.detected_anomalies)
    assert len(rep.auto_research_plans) >= 1
    assert "Disclaimer" in rep.auto_research_plans[0].non_guarantee_disclaimer


def test_agent_simpsons_paradox_mix_shift(agent: AdPilotAgent) -> None:
    rep = agent.run("分析 CMP_006 为什么整体 CTR 下降了？", mode="deterministic")
    assert any(bd.simpsons_paradox_suspected for bd in rep.dimension_breakdowns)
    assert "辛普森悖论" in rep.hypotheses[0].title or "Mix-Shift" in rep.hypotheses[0].title


def test_agent_insufficient_evidence_campaign(agent: AdPilotAgent) -> None:
    rep = agent.run("诊断 CMP_007 是否出现异常？", mode="deterministic")
    assert rep.anomaly_report is not None
    assert rep.anomaly_report.detected_anomalies == []
    assert len(rep.anomaly_report.insufficient_evidence_metrics) == 6
    assert "Insufficient Evidence" in rep.executive_summary or "样本量" in rep.executive_summary


def test_agent_out_of_kb_abstains(agent: AdPilotAgent) -> None:
    rep = agent.run("What are ByteDance TikTok Ads internal proprietary ranking model weights?", mode="deterministic")
    assert rep.intent == "knowledge_qa"
    assert rep.knowledge_available is False
    assert rep.citations == []
    assert "Insufficient knowledge" in rep.executive_summary or "Out of scope" in rep.executive_summary


def test_validator_repairs_fake_root_cause_roi_guarantee_and_bad_numbers(agent: AdPilotAgent) -> None:
    rep = agent.run("请诊断 CMP_002 最近 CTR 下降的原因。", mode="deterministic")
    tampered = rep.model_copy(
        update={
            "mode": "llm",
            "verified_root_cause": "Confirmed root cause is creative fatigue",
            "executive_summary": "已确认业务根因：素材疲劳，更换素材一定能提升ROI 99.5%！",
        }
    )
    repaired = validate_and_repair_report(tampered, deterministic_fallback_summary=rep.executive_summary)
    assert repaired.verified_root_cause is None
    assert repaired.repair_applied is True
    assert "99.5%" not in repaired.executive_summary
    assert "一定能提升ROI" not in repaired.executive_summary


def test_agent_llm_mode_with_mocked_client(agent: AdPilotAgent) -> None:
    fake_payload = LLMDiagnosisPayload(
        executive_summary="对 CMP_002 观察到 CTR 下降约 34.0%（基线约 2.65%），建议验证新素材方案（不保证提升 ROI）。",
        additional_verification_checks=["Audit creative frequency cap rules in ad manager."],
    )
    with patch.object(type(agent.llm), "is_available", new=True):
        with patch.object(
            agent.llm,
            "generate_structured_json",
            return_value=(fake_payload, False, None),
        ):
            rep = agent.run("请诊断 CMP_002 的 CTR 下降。", mode="llm")
            assert rep.mode == "llm"
            assert rep.verified_root_cause is None
            assert rep.validation_passed is True


def test_llm_client_json_retry_repair_with_mocked_openai() -> None:
    from types import SimpleNamespace
    from adpilot.llm.client import OpenAICompatibleClient
    from adpilot.config import Settings

    bad_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="not valid json at all"))]
    )
    good_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='```json\n{"executive_summary": "Grounded summary", "hypothesis_titles": [], "hypothesis_explanations": [], "additional_verification_checks": []}\n```'
                )
            )
        ]
    )

    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: [bad_resp, good_resp].pop(0) if False else None)
        )
    )
    calls = iter([bad_resp, good_resp])
    mock_client.chat.completions.create = lambda **kwargs: next(calls)

    client = OpenAICompatibleClient(settings=Settings(LLM_API_KEY="dummy-test-key"))
    with patch("openai.OpenAI", return_value=mock_client):
        obj, repaired, err = client.generate_structured_json("sys", "usr", LLMDiagnosisPayload)
        assert err is None
        assert repaired is True
        assert obj is not None
        assert obj.executive_summary == "Grounded summary"


@pytest.mark.parametrize(
    "query",
    [
        "如何制作红烧肉？",
        "How does quantum computing work?",
    ],
)
def test_agent_unseen_out_of_domain_queries_abstain(agent: AdPilotAgent, query: str) -> None:
    rep = agent.run(query, mode="deterministic")
    assert rep.intent == "knowledge_qa"
    assert rep.knowledge_available is False
    assert rep.citations == []


