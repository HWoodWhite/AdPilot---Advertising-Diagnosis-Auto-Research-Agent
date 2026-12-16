"""Bilingual Hybrid RAG Retriever (BM25 + Dense SVD/API + RRF + Reranker + Abstention)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Optional
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from adpilot.config import Settings, get_settings
from adpilot.rag.loader import load_knowledge_chunks
from adpilot.schemas.rag import Citation, KnowledgeChunk, RetrievalResult

EN_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "why", "how", "when",
    "where", "which", "who", "in", "on", "at", "for", "of", "to", "and", "or",
    "with", "by", "from", "this", "that", "does", "do", "can", "could", "would",
    "should", "be", "if", "it", "my", "our", "your",
}

ZH_STOP_CHARS = set("的了吗呢吧啊呀哦呢是在有和与及或如果为什么怎么如何什么哪些多少")

ZH_GENERIC_BIGRAMS = {
    "今天", "昨天", "明天", "现在", "多少", "什么", "哪些", "怎样", "如何", "请问", "一下", "可以", "可能", "是否",
}

PROPRIETARY_QUERY_RE = re.compile(
    r"(bytedance|tiktok|meta|google).*(internal|proprietary|secret|weights|hyperparameter|source code|production api)"
    r"|((字节|抖音|tiktok).*(内部|保密|真实线上|超参|权重|源码|内部api|生产数据))",
    re.IGNORECASE,
)


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize mixed English/alphanumeric words and CJK unigrams + bigrams."""
    if not text:
        return []
    tokens: list[str] = []
    # 1. Alphanumeric words (ctr, ocpm, a/b -> a, b, ab)
    for w in re.findall(r"[a-zA-Z0-9_]+", text.lower()):
        if len(w) >= 2 or w.isdigit():
            tokens.append(w)
    # 2. CJK contiguous spans -> unigrams (non-stop) + bigrams
    for span in re.findall(r"[\u4e00-\u9fff]+", text):
        chars = list(span)
        for ch in chars:
            if ch not in ZH_STOP_CHARS:
                tokens.append(ch)
        for i in range(len(chars) - 1):
            tokens.append(chars[i] + chars[i + 1])
    return tokens


def _meaningful_query_terms(query: str) -> list[str]:
    terms: list[str] = []
    for w in re.findall(r"[a-zA-Z0-9_]+", query.lower()):
        if w not in EN_STOPWORDS and (len(w) >= 2 or w.isdigit()):
            terms.append(w)
    for span in re.findall(r"[\u4e00-\u9fff]+", query):
        if len(span) == 1:
            if span not in ZH_STOP_CHARS:
                terms.append(span)
        else:
            for i in range(len(span) - 1):
                bg = span[i : i + 2]
                if bg not in ZH_GENERIC_BIGRAMS and not any(c in ZH_STOP_CHARS for c in bg):
                    terms.append(bg)
    return list(dict.fromkeys(terms))


class AdKnowledgeRetriever:
    """Hybrid BM25 + Dense vector retriever with RRF fusion, reranking, and abstention."""

    def __init__(
        self,
        kb_dir: Optional[Path] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.kb_dir = Path(kb_dir or self.settings.knowledge_base_dir)
        self.chunks: list[KnowledgeChunk] = load_knowledge_chunks(self.kb_dir)
        self.retrieval_mode = "local_hybrid_bm25_svd"

        if not self.chunks:
            self._bm25 = None
            self._vectorizer = None
            self._svd = None
            self._dense_matrix = None
            return

        self._corpus_texts = [
            f"{c.title} {c.section} {' '.join(c.topics)} {c.content}"
            for c in self.chunks
        ]
        self._tokenized_corpus = [tokenize_bilingual(t) for t in self._corpus_texts]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

        # Build local dense TF-IDF + SVD index (always ready as fast local default & fallback)
        self._vectorizer = TfidfVectorizer(
            tokenizer=tokenize_bilingual,
            token_pattern=None,
            lowercase=False,
            max_features=4096,
        )
        tfidf_mat = self._vectorizer.fit_transform(self._corpus_texts)
        max_comp = min(64, tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1)
        if max_comp >= 2:
            self._svd = TruncatedSVD(n_components=max_comp, random_state=42)
            reduced = self._svd.fit_transform(tfidf_mat)
            self._dense_matrix = normalize(reduced)
        else:
            self._svd = None
            self._dense_matrix = normalize(tfidf_mat.toarray())

        # Optional API embedding matrix (lazy-initialized on demand if key configured)
        self._api_dense_matrix: Optional[np.ndarray] = None
        if self.settings.has_embedding_key:
            self._try_build_api_embeddings()

    def _try_build_api_embeddings(self) -> None:
        try:
            from openai import OpenAI

            client_kwargs = {"api_key": self.settings.embedding_api_key}
            if self.settings.embedding_base_url:
                client_kwargs["base_url"] = self.settings.embedding_base_url
            client = OpenAI(**client_kwargs)
            resp = client.embeddings.create(
                model=self.settings.embedding_model,
                input=self._corpus_texts,
            )
            vecs = np.array([item.embedding for item in resp.data], dtype=np.float32)
            self._api_dense_matrix = normalize(vecs)
            self.retrieval_mode = "api_hybrid_bm25_embedding"
        except Exception:
            self._api_dense_matrix = None
            self.retrieval_mode = "local_hybrid_bm25_svd"

    def _encode_query_dense(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        if self._api_dense_matrix is not None and self.settings.has_embedding_key:
            try:
                from openai import OpenAI

                client_kwargs = {"api_key": self.settings.embedding_api_key}
                if self.settings.embedding_base_url:
                    client_kwargs["base_url"] = self.settings.embedding_base_url
                client = OpenAI(**client_kwargs)
                resp = client.embeddings.create(
                    model=self.settings.embedding_model, input=[query]
                )
                q_vec = normalize(
                    np.array([resp.data[0].embedding], dtype=np.float32)
                )[0]
                return q_vec, self._api_dense_matrix
            except Exception:
                pass

        q_tfidf = self._vectorizer.transform([query])
        if self._svd is not None:
            q_vec = normalize(self._svd.transform(q_tfidf))[0]
        else:
            q_vec = normalize(q_tfidf.toarray())[0]
        return q_vec, self._dense_matrix

    def retrieve(self, query: str, top_k: int = 4) -> RetrievalResult:
        if not self.chunks or self._bm25 is None:
            return RetrievalResult(
                query=query,
                retrieval_mode=self.retrieval_mode,  # type: ignore[arg-type]
                has_sufficient_knowledge=False,
                abstention_reason="Knowledge base is empty.",
            )

        # Explicit guard for proprietary internal company parameters/data queries
        if PROPRIETARY_QUERY_RE.search(query):
            return RetrievalResult(
                query=query,
                retrieval_mode=self.retrieval_mode,  # type: ignore[arg-type]
                has_sufficient_knowledge=False,
                abstention_reason=(
                    "Out of scope: Curated knowledge base only covers public educational advertising principles and does not contain proprietary internal platform weights, code, or production parameters."
                ),
                top_score=0.0,
                citations=[],
                chunks=[],
            )

        q_tokens = tokenize_bilingual(query)
        if not q_tokens:
            return RetrievalResult(
                query=query,
                retrieval_mode=self.retrieval_mode,  # type: ignore[arg-type]
                has_sufficient_knowledge=False,
                abstention_reason="Query contains no indexable terms.",
            )

        bm25_raw = np.array(self._bm25.get_scores(q_tokens), dtype=float)
        q_dense, doc_dense = self._encode_query_dense(query)
        dense_raw = doc_dense @ q_dense

        # Normalize for scoring & reranking
        bm25_max = float(np.max(bm25_raw)) if len(bm25_raw) else 0.0
        bm25_norm = bm25_raw / bm25_max if bm25_max > 1e-9 else np.zeros_like(bm25_raw)
        dense_clipped = np.clip(dense_raw, 0.0, 1.0)

        # RRF fusion over sparse + dense rankings
        sparse_order = np.argsort(-bm25_raw)
        dense_order = np.argsort(-dense_raw)
        sparse_ranks = {int(idx): r + 1 for r, idx in enumerate(sparse_order)}
        dense_ranks = {int(idx): r + 1 for r, idx in enumerate(dense_order)}

        rrf_k = 60.0
        candidate_indices = set(sparse_order[: max(top_k * 3, 8)].tolist()) | set(
            dense_order[: max(top_k * 3, 8)].tolist()
        )

        # Lightweight reranker combining RRF, normalized BM25, cosine similarity, and title/topic match
        q_terms = _meaningful_query_terms(query)
        scored_candidates: list[tuple[int, float]] = []
        for idx in candidate_indices:
            chunk = self.chunks[idx]
            header_text = f"{chunk.title} {chunk.section} {' '.join(chunk.topics)}".lower()
            full_text = f"{header_text} {chunk.content}".lower()

            term_hits = sum(1 for t in q_terms if t in full_text)
            header_hits = sum(1 for t in q_terms if t in header_text)
            term_coverage = term_hits / len(q_terms) if q_terms else 0.0
            header_bonus = min(0.25, 0.08 * header_hits)

            rrf_score = (1.0 / (rrf_k + sparse_ranks[idx])) + (
                1.0 / (rrf_k + dense_ranks[idx])
            )
            rerank_score = (
                0.35 * float(bm25_norm[idx])
                + 0.35 * float(dense_clipped[idx])
                + 0.20 * term_coverage
                + header_bonus
                + 0.50 * rrf_score
            )
            scored_candidates.append((idx, float(rerank_score)))

        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        best_idx, best_rerank = scored_candidates[0]
        best_bm25 = float(bm25_raw[best_idx])
        best_dense = float(dense_raw[best_idx])
        best_text = (
            f"{self.chunks[best_idx].title} {self.chunks[best_idx].section} "
            f"{' '.join(self.chunks[best_idx].topics)} {self.chunks[best_idx].content}"
        ).lower()
        meaningful_hits = sum(1 for t in q_terms if t in best_text)
        term_cov = meaningful_hits / len(q_terms) if q_terms else 0.0

        # Calibrated Abstention Gate: require real lexical or strong domain term coverage
        if (
            meaningful_hits == 0
            or (len(q_terms) >= 3 and term_cov < 0.22 and best_bm25 < 7.0)
            or (best_bm25 < 2.2 and best_dense < 0.34)
        ):
            return RetrievalResult(
                query=query,
                retrieval_mode=self.retrieval_mode,  # type: ignore[arg-type]
                has_sufficient_knowledge=False,
                abstention_reason=(
                    f"Insufficient knowledge coverage in local curated KB (top BM25={best_bm25:.2f}, dense_sim={best_dense:.2f}, term_hits={meaningful_hits})."
                ),
                top_score=round(best_rerank, 4),
                citations=[],
                chunks=[],
            )

        selected = scored_candidates[:top_k]
        citations: list[Citation] = []
        chunks_out: list[KnowledgeChunk] = []
        for idx, r_score in selected:
            # Skip near-zero tail noise if we already have at least 1 strong hit
            if chunks_out and float(bm25_raw[idx]) < 0.6 and float(dense_raw[idx]) < 0.22:
                continue
            ch = self.chunks[idx]
            chunks_out.append(ch)
            snippet = ch.content[:240].replace("\n", " ").strip()
            if len(ch.content) > 240:
                snippet += "..."
            citations.append(
                Citation(
                    doc_id=ch.doc_id,
                    title=ch.title,
                    section=ch.section,
                    source_type=ch.source_type,
                    source_note=ch.source_note,
                    version=ch.version,
                    score=round(r_score, 4),
                    bm25_score=round(float(bm25_raw[idx]), 4),
                    dense_score=round(float(dense_raw[idx]), 4),
                    snippet=snippet,
                )
            )

        return RetrievalResult(
            query=query,
            retrieval_mode=self.retrieval_mode,  # type: ignore[arg-type]
            has_sufficient_knowledge=True,
            abstention_reason=None,
            top_score=round(best_rerank, 4),
            citations=citations,
            chunks=chunks_out,
        )
