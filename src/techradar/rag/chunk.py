"""Chunking — strategy varies by document type (a deliberate RAG choice).

- abstract_only docs (ArXiv, OSTI): the title+abstract is one coherent semantic unit
  (~150-300 words). Splitting it hurts retrieval, so we keep it as a single chunk.
- full_text regulatory docs: long and densely cross-referenced, so we split into
  ~800-token windows with 100-token overlap to preserve clause context across boundaries.

Token counting uses a cheap ~4-chars/token heuristic to avoid a tokenizer dependency at
ingest time; chunk boundaries are placed on whitespace.
"""
from __future__ import annotations

from ..schema import Bucket, Chunk, Document, StorageMode

CHARS_PER_TOKEN = 4
FULLTEXT_CHUNK_TOKENS = 800
FULLTEXT_OVERLAP_TOKENS = 100


def _split_long(text: str, size_tokens: int, overlap_tokens: int) -> list[str]:
    size = size_tokens * CHARS_PER_TOKEN
    overlap = overlap_tokens * CHARS_PER_TOKEN
    words = text.split()
    chunks, cur, cur_len = [], [], 0
    for w in words:
        cur.append(w)
        cur_len += len(w) + 1
        if cur_len >= size:
            chunks.append(" ".join(cur))
            # carry an overlap tail into the next window
            tail, tlen = [], 0
            for tw in reversed(cur):
                if tlen >= overlap:
                    break
                tail.insert(0, tw)
                tlen += len(tw) + 1
            cur, cur_len = tail, tlen
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_document(doc: Document) -> list[Chunk]:
    pub_ts = None
    if doc.publication_date:
        import datetime as _dt

        pub_ts = int(_dt.datetime.combine(doc.publication_date, _dt.time()).timestamp())

    def make(idx: int, text: str) -> Chunk:
        return Chunk(
            chunk_id=f"{doc.doc_id}#{idx}",
            doc_id=doc.doc_id,
            chunk_index=idx,
            text=text,
            kb_bucket=doc.kb_bucket if isinstance(doc.kb_bucket, Bucket) else Bucket(doc.kb_bucket),
            sub_bucket=doc.sub_bucket,
            source=doc.source,
            doc_type=doc.doc_type,
            title=doc.title,
            publication_ts=pub_ts,
            is_stale=doc.is_stale,
            storage_mode=doc.storage_mode.value,
        )

    if doc.storage_mode == StorageMode.full_text and doc.full_text:
        body = f"{doc.title}\n\n{doc.full_text}"
        parts = _split_long(body, FULLTEXT_CHUNK_TOKENS, FULLTEXT_OVERLAP_TOKENS)
        return [make(i, p) for i, p in enumerate(parts)] or [make(0, body)]

    # abstract_only / hyperlink_only -> single chunk of whatever text we have
    return [make(0, doc.retrievable_text())]
