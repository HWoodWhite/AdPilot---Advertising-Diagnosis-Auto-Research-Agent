"""Markdown knowledge base loader with YAML frontmatter and section-level chunking."""

from __future__ import annotations

from pathlib import Path
import re
import yaml

from adpilot.schemas.rag import KnowledgeChunk

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)
HEADER_RE = re.compile(r"^(#{2,3})\s+(.+)$", re.MULTILINE)


def load_knowledge_chunks(kb_dir: Path, max_chunk_chars: int = 1200) -> list[KnowledgeChunk]:
    """Load and chunk Markdown documents from knowledge_base/ while preserving provenance."""
    kb_path = Path(kb_dir)
    if not kb_path.exists():
        return []

    chunks: list[KnowledgeChunk] = []
    for md_file in sorted(kb_path.glob("*.md")):
        raw = md_file.read_text(encoding="utf-8")
        meta: dict = {}
        body = raw

        m = FRONTMATTER_RE.match(raw)
        if m:
            meta = yaml.safe_load(m.group(1)) or {}
            body = m.group(2)

        doc_id = str(meta.get("doc_id") or md_file.stem)
        title = str(meta.get("title") or md_file.stem)
        source_type = str(meta.get("source_type") or "curated_educational_reference")
        source_note = str(
            meta.get("source_note") or "Curated educational reference for demonstration"
        )
        version = str(meta.get("version") or "1.0.0")
        topics = [str(t) for t in (meta.get("topics") or [])]

        sections = _split_by_headers(body, default_section=title)
        idx = 0
        for sec_title, sec_body in sections:
            cleaned = sec_body.strip()
            if not cleaned:
                continue
            for sub_text in _split_long_text(cleaned, max_chars=max_chunk_chars):
                idx += 1
                chunks.append(
                    KnowledgeChunk(
                        chunk_id=f"{doc_id}__c{idx}",
                        doc_id=doc_id,
                        title=title,
                        section=sec_title,
                        source_type=source_type,
                        source_note=source_note,
                        version=version,
                        topics=topics,
                        content=sub_text,
                    )
                )
    return chunks


def _split_by_headers(body: str, default_section: str) -> list[tuple[str, str]]:
    matches = list(HEADER_RE.finditer(body))
    if not matches:
        return [(default_section, body)]

    sections: list[tuple[str, str]] = []
    preamble = body[: matches[0].start()].strip()
    if preamble:
        sections.append((default_section, preamble))

    for i, match in enumerate(matches):
        sec_title = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        sections.append((sec_title, body[start:end]))
    return sections


def _split_long_text(text: str, max_chars: int = 1200) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    out: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for p in paragraphs:
        if buf and buf_len + len(p) + 2 > max_chars:
            out.append("\n\n".join(buf))
            # 1-paragraph overlap for context continuity
            last = buf[-1]
            buf = [last, p] if len(last) < max_chars // 2 else [p]
            buf_len = sum(len(x) for x in buf) + 2
        else:
            buf.append(p)
            buf_len += len(p) + 2
    if buf:
        out.append("\n\n".join(buf))
    return out
