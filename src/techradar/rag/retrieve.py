"""High-level retrieval: bucket-scoped search, optional rerank, context assembly with
staleness flags + source priority, and KB-vs-web hybrid resolution with a logged path.

Resolution policy (argued in DESIGN.md): KB-first. Fall back to web search only when KB
confidence is low (top-1 similarity < threshold) or the KB returned nothing, AND web
fallback is enabled. Every retrieval records resolution_path in {kb_only, kb+web, web_fallback}.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass, field
from typing import Optional

from ..config import env, env_bool
from ..db import Database
from .embed import Embedder, rerank, rerank_enabled
from .index import VectorIndex
from .websearch import web_enabled, web_search

# Lower = higher authority. Used for context ordering and conflict resolution.
SOURCE_PRIORITY = {"regulatory": 1, "research": 2, "practitioner": 3}


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float
    bucket: str
    sub_bucket: str
    source: str
    doc_type: str
    canonical_url: str
    publication_date: Optional[str]
    is_stale: bool
    stale_reason: Optional[str]
    source_priority: int


@dataclass
class RetrievalResult:
    query: str
    hits: list[Hit] = field(default_factory=list)
    web_results: list[dict] = field(default_factory=list)
    resolution_path: str = "kb_only"   # kb_only | kb+web | web_fallback
    confidence: float = 0.0
    buckets_searched: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "resolution_path": self.resolution_path,
            "confidence": round(self.confidence, 4),
            "buckets_searched": self.buckets_searched,
            "hits": [asdict(h) for h in self.hits],
            "web_results": self.web_results,
        }


def _to_ts(d) -> Optional[int]:
    if d is None:
        return None
    if isinstance(d, str):
        d = _dt.date.fromisoformat(d[:10])
    return int(_dt.datetime.combine(d, _dt.time()).timestamp())


class Retriever:
    def __init__(self, db: Optional[Database] = None, index: Optional[VectorIndex] = None,
                 embedder: Optional[Embedder] = None):
        self.db = db or Database()
        self.index = index or VectorIndex()
        self.embedder = embedder or Embedder()
        self.conf_threshold = float(env("TECHRADAR_KB_CONF_THRESHOLD", "0.30"))

    def retrieve(
        self,
        query: str,
        buckets: Optional[list[str]] = None,
        sub_buckets: Optional[list[str]] = None,
        date_from=None,
        date_to=None,
        exclude_stale: bool = True,
        top_k: int = 8,
        allow_web: bool = True,
    ) -> RetrievalResult:
        search_buckets = buckets or self.index.buckets()
        qvec = self.embedder.embed_query(query)
        oversample = 4 if rerank_enabled() else 1

        raw: list[dict] = []
        for b in search_buckets:
            raw.extend(self.index.search(
                bucket=b, query_embedding=qvec, top_k=top_k,
                sub_buckets=sub_buckets, date_from_ts=_to_ts(date_from),
                date_to_ts=_to_ts(date_to), exclude_stale=exclude_stale, oversample=oversample,
            ))

        if rerank_enabled() and raw:
            raw = rerank(query, raw)
        else:
            raw.sort(key=lambda r: r["score"], reverse=True)
        raw = raw[:top_k]

        hits = [self._to_hit(r) for r in raw]
        result = RetrievalResult(
            query=query, hits=hits,
            confidence=hits[0].score if hits else 0.0,
            buckets_searched=search_buckets,
        )

        # KB-vs-web hybrid resolution
        low_conf = (not hits) or (result.confidence < self.conf_threshold)
        if allow_web and web_enabled() and low_conf:
            result.web_results = web_search(query)
            if result.web_results:
                result.resolution_path = "web_fallback" if not hits else "kb+web"
        return result

    def _to_hit(self, r: dict) -> Hit:
        meta = r["metadata"]
        doc = self.db.get_document(meta["doc_id"])
        pub = doc.publication_date.isoformat() if (doc and doc.publication_date) else None
        return Hit(
            chunk_id=r["chunk_id"],
            doc_id=meta["doc_id"],
            title=meta.get("title", "") or (doc.title if doc else ""),
            text=r["text"],
            score=round(r.get("rerank_score", r["score"]), 4),
            bucket=meta.get("kb_bucket", ""),
            sub_bucket=meta.get("sub_bucket", ""),
            source=meta.get("source", ""),
            doc_type=meta.get("doc_type", ""),
            canonical_url=doc.canonical_url if doc else "",
            publication_date=pub,
            is_stale=bool(meta.get("is_stale")) or (doc.is_stale if doc else False),
            stale_reason=doc.stale_reason if doc else None,
            source_priority=SOURCE_PRIORITY.get(meta.get("kb_bucket", ""), 9),
        )
