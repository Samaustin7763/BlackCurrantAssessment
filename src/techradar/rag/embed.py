"""Embedding + optional reranking. Models are loaded lazily so the MCP server can
start in <2s and only pay the model-load cost on the first query.

Default model: BAAI/bge-small-en-v1.5 (384-dim). Chosen for a strong quality/latency
trade-off at 50k scale on a laptop. Alternatives considered (see DESIGN.md):
all-MiniLM-L6-v2 (faster, weaker), bge-base/large (better, slower & larger).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from ..config import env, env_bool

# bge models recommend a query prefix for retrieval; passages use the raw text.
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=2)
def _model(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


@lru_cache(maxsize=1)
def _reranker(name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name)


class Embedder:
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or env("TECHRADAR_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
        self._is_bge = "bge" in self.model_name.lower()

    def embed_passages(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        m = _model(self.model_name)
        vecs = m.encode(
            texts, batch_size=batch_size, normalize_embeddings=True,
            show_progress_bar=len(texts) > 2000,
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        m = _model(self.model_name)
        q = (_QUERY_PREFIX + text) if self._is_bge else text
        return m.encode([q], normalize_embeddings=True)[0].tolist()


def rerank_enabled() -> bool:
    return env_bool("TECHRADAR_RERANK", False)


def rerank(query: str, candidates: list[dict], text_key: str = "text") -> list[dict]:
    """Re-score candidates with a cross-encoder; returns them sorted best-first."""
    if not candidates:
        return candidates
    name = env("TECHRADAR_RERANK_MODEL", "BAAI/bge-reranker-base")
    ce = _reranker(name)
    scores = ce.predict([(query, c[text_key]) for c in candidates])
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
