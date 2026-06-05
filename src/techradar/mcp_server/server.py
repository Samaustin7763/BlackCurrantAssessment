"""TechRadar MCP server — exposes the knowledge base to Claude Code and any MCP client.

Tools:
  - kb_search        : semantic search, optional bucket/sub-bucket scoping, date filtering,
                       stale-document exclusion.
  - kb_get_document  : full metadata + content for a document by ID.
  - kb_status        : corpus health — counts by bucket, last fetch per source, index freshness.

Fast startup (<2s): nothing heavy is constructed at import. The DB, vector index, and the
embedding model are created lazily on first use. Every response is stamped with
`data_freshness` (the most recent last-checked timestamp across the corpus).
"""
from __future__ import annotations

from typing import Optional

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("techradar")

_db = None
_retriever = None


def _get_db():
    global _db
    if _db is None:
        from ..db import Database
        _db = Database()
    return _db


def _get_retriever():
    global _retriever
    if _retriever is None:
        from ..rag.retrieve import Retriever
        _retriever = Retriever(db=_get_db())
    return _retriever


def _freshness() -> Optional[str]:
    return _get_db().data_freshness()


@mcp.tool()
def kb_search(
    query: str,
    buckets: Optional[list[str]] = None,
    sub_buckets: Optional[list[str]] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    exclude_stale: bool = True,
    top_k: int = 8,
) -> dict:
    """Semantic search over the knowledge base.

    Args:
        query: natural-language query.
        buckets: restrict to KB buckets, e.g. ["regulatory"] or ["research"]. Bucket
            scoping is an index-level pre-filter (other buckets' vectors are not scanned).
        sub_buckets: restrict to sub-buckets, e.g. ["power-systems-control"] or an agency slug.
        date_from / date_to: ISO dates (YYYY-MM-DD) bounding publication date.
        exclude_stale: drop documents flagged stale (default True).
        top_k: number of results.
    """
    r = _get_retriever().retrieve(
        query=query, buckets=buckets, sub_buckets=sub_buckets,
        date_from=date_from, date_to=date_to, exclude_stale=exclude_stale, top_k=top_k,
    )
    return {
        "data_freshness": _freshness(),
        "query": query,
        "resolution_path": r.resolution_path,
        "confidence": round(r.confidence, 4),
        "buckets_searched": r.buckets_searched,
        "results": [
            {
                "doc_id": h.doc_id,
                "title": h.title,
                "snippet": h.text[:600],
                "score": h.score,
                "bucket": h.bucket,
                "sub_bucket": h.sub_bucket,
                "source": h.source,
                "doc_type": h.doc_type,
                "publication_date": h.publication_date,
                "url": h.canonical_url,
                "is_stale": h.is_stale,
                "stale_reason": h.stale_reason,
            }
            for h in r.hits
        ],
        "web_results": r.web_results,
    }


@mcp.tool()
def kb_get_document(doc_id: str) -> dict:
    """Return full metadata and stored content for a document by its ID."""
    doc = _get_db().get_document(doc_id)
    if not doc:
        return {"data_freshness": _freshness(), "error": f"document not found: {doc_id}"}
    return {
        "data_freshness": _freshness(),
        "document": {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "source": doc.source,
            "doc_type": doc.doc_type,
            "kb_bucket": doc.kb_bucket.value,
            "sub_bucket": doc.sub_bucket,
            "url": doc.canonical_url,
            "publication_date": doc.publication_date.isoformat() if doc.publication_date else None,
            "effective_start": doc.effective_start.isoformat() if doc.effective_start else None,
            "effective_end": doc.effective_end.isoformat() if doc.effective_end else None,
            "storage_mode": doc.storage_mode.value,
            "abstract": doc.abstract,
            "full_text": doc.full_text,
            "domain_tags": doc.domain_tags,
            "arxiv_id": doc.arxiv_id,
            "doi": doc.doi,
            "osti_id": doc.osti_id,
            "docket": doc.docket,
            "version": doc.version,
            "is_stale": doc.is_stale,
            "stale_reason": doc.stale_reason,
            "superseded_by": doc.superseded_by,
        },
    }


@mcp.tool()
def kb_status() -> dict:
    """Corpus health: document counts by bucket/source, stale counts, last fetch per
    source, vector-index counts, and overall data freshness."""
    db = _get_db()
    from ..rag.index import VectorIndex

    index = VectorIndex()
    index_counts = {b: index.count(b) for b in index.buckets()}
    return {
        "data_freshness": _freshness(),
        "total_documents": db.total_docs(),
        "documents_by_bucket": db.counts_by_bucket(),
        "documents_by_source": db.counts_by_source(),
        "stale_by_bucket": db.stale_counts_by_bucket(),
        "last_fetch_per_source": db.last_fetch_per_source(),
        "index_chunks_by_bucket": index_counts,
    }


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
