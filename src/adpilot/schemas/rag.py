"""Pydantic schemas for curated advertising knowledge base and hybrid RAG retrieval."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class KnowledgeChunk(BaseModel):
    """One indexed section/chunk from a curated knowledge document."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    source_type: str = "curated_educational_reference"
    source_note: str
    version: str = "1.0.0"
    topics: list[str] = Field(default_factory=list)
    content: str


class Citation(BaseModel):
    """Source citation attached to retrieved knowledge chunks."""

    doc_id: str
    title: str
    section: str
    source_type: str
    source_note: str
    version: str
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    snippet: str


class RetrievalResult(BaseModel):
    """Result of Hybrid RAG retrieval with explicit abstention support."""

    query: str
    retrieval_mode: Literal["local_hybrid_bm25_svd", "api_hybrid_bm25_embedding"] = (
        "local_hybrid_bm25_svd"
    )
    has_sufficient_knowledge: bool = True
    abstention_reason: Optional[str] = None
    top_score: float = 0.0
    citations: list[Citation] = Field(default_factory=list)
    chunks: list[KnowledgeChunk] = Field(default_factory=list)


class LiteraturePaper(BaseModel):
    """Verified academic/industry literature entry from curated catalog or live ArXiv."""

    paper_id: str
    arxiv_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int
    url: str
    source: Literal["curated_verified_catalog", "live_arxiv_api"] = (
        "curated_verified_catalog"
    )
    topics: list[str] = Field(default_factory=list)
    funnel_stages: list[str] = Field(default_factory=list)
    summary: str
    relevance_score: float = 0.0


class LiteratureSearchResult(BaseModel):
    """Output of automated advertising literature search with abstention support."""

    query: str
    search_mode: Literal["curated_offline", "hybrid_live_arxiv"] = "curated_offline"
    has_relevant_papers: bool = True
    abstention_reason: Optional[str] = None
    papers: list[LiteraturePaper] = Field(default_factory=list)
