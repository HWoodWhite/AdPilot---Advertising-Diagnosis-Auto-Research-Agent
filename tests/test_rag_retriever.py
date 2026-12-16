"""Tests for curated knowledge base loader and bilingual Hybrid RAG retriever."""

from __future__ import annotations

import pytest

from adpilot.rag.retriever import AdKnowledgeRetriever


@pytest.fixture(scope="module")
def retriever() -> AdKnowledgeRetriever:
    return AdKnowledgeRetriever()


def test_knowledge_chunks_preserve_provenance(retriever: AdKnowledgeRetriever) -> None:
    assert len(retriever.chunks) >= 10
    for ch in retriever.chunks:
        assert ch.doc_id
        assert ch.title
        assert ch.section
        assert ch.source_type == "curated_educational_reference"
        assert ch.source_note
        assert ch.version


def test_bilingual_in_domain_retrieval_and_citations(retriever: AdKnowledgeRetriever) -> None:
    res_zh = retriever.retrieve("召回、粗排、精排和混排在广告投放漏斗中有什么区别？eCPM公式是什么？", top_k=3)
    assert res_zh.has_sufficient_knowledge is True
    assert len(res_zh.citations) >= 1
    assert any("kb_02" in c.doc_id for c in res_zh.citations)

    res_en = retriever.retrieve("How to calculate A/B testing sample size MDE and guardrail metrics?", top_k=3)
    assert res_en.has_sufficient_knowledge is True
    assert len(res_en.citations) >= 1
    assert any("kb_05" in c.doc_id for c in res_en.citations)

    res_simpson = retriever.retrieve("辛普森悖论 Mix-Shift 流量结构变化如何排查？", top_k=3)
    assert res_simpson.has_sufficient_knowledge is True
    assert any("kb_04" in c.doc_id for c in res_simpson.citations)


@pytest.mark.parametrize(
    "query",
    [
        "今天比特币价格涨到多少美元了？",
        "今天杭州天气预报需要穿什么衣服？",
        "What is the weather forecast in Tokyo tomorrow?",
        "What are ByteDance TikTok Ads internal proprietary ranking model weights?",
        "字节跳动内部生产环境的精排超参数权重是多少？",
    ],
)
def test_out_of_kb_queries_trigger_abstention(retriever: AdKnowledgeRetriever, query: str) -> None:
    res = retriever.retrieve(query, top_k=3)
    assert res.has_sufficient_knowledge is False
    assert res.citations == []
    assert res.abstention_reason is not None
