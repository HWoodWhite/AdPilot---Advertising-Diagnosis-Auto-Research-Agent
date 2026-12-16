"""Tests for automated advertising literature research (curated ArXiv catalog + live XML fallback)."""

from __future__ import annotations

from unittest.mock import patch
from types import SimpleNamespace
import pytest

from adpilot.research.literature import LiteratureResearcher


@pytest.fixture(scope="module")
def researcher() -> LiteratureResearcher:
    return LiteratureResearcher()


def test_curated_catalog_loads_12_verified_arxiv_papers(researcher: LiteratureResearcher) -> None:
    assert researcher.catalog_size == 12
    res = researcher.search("CTR prediction creative fatigue", top_k=3)
    assert res.has_relevant_papers is True
    assert len(res.papers) >= 1
    for p in res.papers:
        assert p.url.startswith("https://arxiv.org/abs/")
        assert p.source == "curated_verified_catalog"
        assert len(p.authors) >= 1


def test_bilingual_literature_retrieval_matches_funnel_stages(researcher: LiteratureResearcher) -> None:
    res_fatigue = researcher.search("素材疲劳 频控 创意 CTR下降", funnel_stages=["creative"], top_k=3, language="zh")
    assert res_fatigue.has_relevant_papers is True
    assert any("1908.08936" in p.arxiv_id for p in res_fatigue.papers)

    res_srm = researcher.search("A/B test Sample Ratio Mismatch randomization mix shift", funnel_stages=["traffic_mix_shift"], top_k=3, language="en")
    assert res_srm.has_relevant_papers is True
    assert any("2208.07766" in p.arxiv_id for p in res_srm.papers)


def test_out_of_domain_and_proprietary_queries_abstain(researcher: LiteratureResearcher) -> None:
    for q in ["如何制作红烧肉？", "ByteDance TikTok Ads internal proprietary model weights"]:
        res = researcher.search(q, top_k=3)
        assert res.has_relevant_papers is False
        assert res.papers == []
        assert res.abstention_reason is not None


def test_mocked_live_arxiv_enrichment_and_network_fallback(researcher: LiteratureResearcher) -> None:
    sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2501.99999v1</id>
        <published>2025-01-10T00:00:00Z</published>
        <title>Mocked Live Advertising Bidding Paper</title>
        <summary>Evaluates live automated bidding optimization in online display ads.</summary>
        <author><name>Alice Researcher</name></author>
      </entry>
    </feed>"""

    fake_resp = SimpleNamespace(text=sample_xml, raise_for_status=lambda: None)
    with patch("adpilot.research.literature.httpx.get", return_value=fake_resp):
        res = researcher.search(
            "automated bidding optimization",
            top_k=2,
            enable_live_arxiv=True,
            language="en",
        )
        assert res.search_mode == "hybrid_live_arxiv"
        assert any(p.source == "live_arxiv_api" and p.arxiv_id == "2501.99999v1" for p in res.papers)

    # Network failure gracefully falls back to curated catalog without crashing
    with patch("adpilot.research.literature.httpx.get", side_effect=RuntimeError("network timeout")):
        res_fb = researcher.search(
            "creative fatigue CTR",
            top_k=2,
            enable_live_arxiv=True,
            language="zh",
        )
        assert res_fb.has_relevant_papers is True
        assert len(res_fb.papers) >= 1
