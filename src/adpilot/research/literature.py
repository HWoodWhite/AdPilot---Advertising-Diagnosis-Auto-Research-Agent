"""Automated Advertising Literature Researcher (curated verified ArXiv catalog + optional live ArXiv API)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Optional
import urllib.parse
import xml.etree.ElementTree as ET

import httpx
import numpy as np
from rank_bm25 import BM25Okapi

from adpilot.config import Settings, get_settings
from adpilot.rag.retriever import (
    PROPRIETARY_QUERY_RE,
    _meaningful_query_terms,
    tokenize_bilingual,
)
from adpilot.schemas.rag import LiteraturePaper, LiteratureSearchResult

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


class LiteratureResearcher:
    """Searches curated ArXiv advertising papers and optionally queries live ArXiv Atom API."""

    def __init__(
        self,
        catalog_path: Optional[Path] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.catalog_path = Path(catalog_path or self.settings.literature_catalog_path)
        self._records: list[dict] = []
        if self.catalog_path.exists():
            self._records = json.loads(self.catalog_path.read_text(encoding="utf-8"))

        self._corpus_tokens: list[list[str]] = []
        self._bm25: Optional[BM25Okapi] = None
        if self._records:
            texts = [
                f"{r['title']} {' '.join(r.get('topics', []))} {' '.join(r.get('funnel_stages', []))} "
                f"{r.get('summary_zh', '')} {r.get('summary_en', '')}"
                for r in self._records
            ]
            self._corpus_tokens = [tokenize_bilingual(t) for t in texts]
            self._bm25 = BM25Okapi(self._corpus_tokens)

    @property
    def catalog_size(self) -> int:
        return len(self._records)

    def search(
        self,
        query: str,
        funnel_stages: Optional[list[str]] = None,
        top_k: int = 3,
        enable_live_arxiv: Optional[bool] = None,
        language: str = "zh",
    ) -> LiteratureSearchResult:
        use_live = (
            self.settings.enable_live_arxiv
            if enable_live_arxiv is None
            else enable_live_arxiv
        )
        mode = "hybrid_live_arxiv" if use_live else "curated_offline"

        if PROPRIETARY_QUERY_RE.search(query):
            return LiteratureSearchResult(
                query=query,
                search_mode=mode,  # type: ignore[arg-type]
                has_relevant_papers=False,
                abstention_reason=(
                    "Out of scope: Automated literature research covers public academic papers (ArXiv) and cannot retrieve proprietary internal platform algorithms or parameters."
                ),
                papers=[],
            )

        if not self._records or self._bm25 is None:
            return LiteratureSearchResult(
                query=query,
                search_mode=mode,  # type: ignore[arg-type]
                has_relevant_papers=False,
                abstention_reason="Curated literature catalog is empty.",
                papers=[],
            )

        q_tokens = tokenize_bilingual(query)
        q_terms = _meaningful_query_terms(query)
        stage_set = {s.lower() for s in (funnel_stages or [])}

        scores_bm25 = (
            np.array(self._bm25.get_scores(q_tokens), dtype=float)
            if q_tokens
            else np.zeros(len(self._records))
        )
        max_bm25 = float(np.max(scores_bm25)) if len(scores_bm25) else 0.0

        scored: list[tuple[int, float, float, int]] = []
        for idx, rec in enumerate(self._records):
            doc_text = (
                f"{rec['title']} {' '.join(rec.get('topics', []))} "
                f"{' '.join(rec.get('funnel_stages', []))} "
                f"{rec.get('summary_zh', '')} {rec.get('summary_en', '')}"
            ).lower()
            term_hits = sum(1 for t in q_terms if t in doc_text)
            stage_overlap = len(stage_set & {s.lower() for s in rec.get("funnel_stages", [])})
            norm_bm25 = float(scores_bm25[idx]) / max_bm25 if max_bm25 > 1e-9 else 0.0
            comb = 0.65 * norm_bm25 + 0.25 * min(1.0, stage_overlap * 0.5) + 0.10 * (
                term_hits / max(1, len(q_terms))
            )
            scored.append((idx, comb, float(scores_bm25[idx]), term_hits + stage_overlap))

        scored.sort(key=lambda x: x[1], reverse=True)
        best_idx, _, best_bm25, best_hits = scored[0]

        # Abstain on clearly out-of-domain queries when no funnel stage hints were provided
        if not stage_set and (best_hits == 0 or (best_bm25 < 1.8 and len(q_terms) >= 2)):
            return LiteratureSearchResult(
                query=query,
                search_mode=mode,  # type: ignore[arg-type]
                has_relevant_papers=False,
                abstention_reason=(
                    f"No relevant advertising/experimentation papers found for query (bm25={best_bm25:.2f}, hits={best_hits})."
                ),
                papers=[],
            )

        papers: list[LiteraturePaper] = []
        seen_base_ids: set[str] = set()
        for idx, score, bm25_val, hits in scored[:top_k]:
            if papers and hits == 0 and bm25_val < 0.8:
                continue
            rec = self._records[idx]
            base_id = rec["arxiv_id"].split("v")[0]
            seen_base_ids.add(base_id)
            summary = rec["summary_zh"] if language == "zh" else rec["summary_en"]
            papers.append(
                LiteraturePaper(
                    paper_id=rec["paper_id"],
                    arxiv_id=rec["arxiv_id"],
                    title=rec["title"],
                    authors=rec.get("authors", []),
                    year=int(rec["year"]),
                    url=rec["url"],
                    source="curated_verified_catalog",
                    topics=rec.get("topics", []),
                    funnel_stages=rec.get("funnel_stages", []),
                    summary=summary,
                    relevance_score=round(score, 4),
                )
            )

        # Optional live ArXiv enrichment (falls back gracefully on network/timeout issues)
        if use_live:
            live_papers = self._query_live_arxiv(query=query, max_results=2)
            for lp in live_papers:
                base_id = lp.arxiv_id.split("v")[0]
                if base_id not in seen_base_ids and len(papers) < top_k + 2:
                    seen_base_ids.add(base_id)
                    papers.append(lp)

        return LiteratureSearchResult(
            query=query,
            search_mode=mode,  # type: ignore[arg-type]
            has_relevant_papers=len(papers) > 0,
            papers=papers,
        )

    @staticmethod
    def _query_live_arxiv(query: str, max_results: int = 2) -> list[LiteraturePaper]:
        # Build clean ASCII search keywords for ArXiv API
        ascii_terms = re.findall(r"[a-zA-Z0-9_]+", query)
        keywords = [t for t in ascii_terms if len(t) >= 2][:5]
        if not keywords:
            keywords = ["advertising", "CTR"]
        search_expr = " AND ".join(f"all:{k}" for k in keywords)
        url = (
            f"{ARXIV_API_URL}?search_query={urllib.parse.quote(search_expr)}"
            f"&start=0&max_results={max_results}"
        )
        try:
            resp = httpx.get(url, timeout=5.0)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            out: list[LiteraturePaper] = []
            for entry in root.findall("atom:entry", ATOM_NS):
                raw_id = entry.findtext("atom:id", "", ATOM_NS).strip()
                arxiv_id = raw_id.split("/abs/")[-1] if "/abs/" in raw_id else raw_id
                title = " ".join(
                    (entry.findtext("atom:title", "", ATOM_NS) or "").split()
                )
                summary = " ".join(
                    (entry.findtext("atom:summary", "", ATOM_NS) or "").split()
                )[:360]
                pub = entry.findtext("atom:published", "2024", ATOM_NS)[:4]
                year = int(pub) if pub.isdigit() else 2024
                authors = [
                    a.findtext("atom:name", "", ATOM_NS)
                    for a in entry.findall("atom:author", ATOM_NS)
                ][:4]
                if not arxiv_id or not title:
                    continue
                out.append(
                    LiteraturePaper(
                        paper_id=f"live_{arxiv_id.replace('.', '_')}",
                        arxiv_id=arxiv_id,
                        title=title,
                        authors=[a for a in authors if a],
                        year=year,
                        url=f"https://arxiv.org/abs/{arxiv_id}",
                        source="live_arxiv_api",
                        topics=keywords,
                        funnel_stages=[],
                        summary=summary,
                        relevance_score=0.5,
                    )
                )
            return out
        except Exception:
            return []
