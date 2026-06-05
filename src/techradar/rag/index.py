"""Vector index over ChromaDB, with **one collection per KB bucket**.

Bucket isolation is structural: a regulatory query opens the `regulatory` collection and
the ArXiv vectors are never touched. This is the spec's "pre-filter at the index level,
not post-filter" requirement — bucket scoping costs nothing because the ArXiv index is not
scanned at all. Sub-bucket / date / staleness are applied as Chroma `where` pre-filters
*within* the selected collection (also evaluated during search, not after a full scan).
"""
from __future__ import annotations

from typing import Iterable, Optional

import chromadb
from chromadb.config import Settings

from ..config import CHROMA_DIR
from ..db import Database
from ..schema import Document
from .chunk import chunk_document
from .embed import Embedder

COLLECTION_PREFIX = "techradar_"


def _collection_name(bucket: str) -> str:
    return f"{COLLECTION_PREFIX}{bucket}"


class VectorIndex:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
        )

    def _collection(self, bucket: str):
        return self.client.get_or_create_collection(
            name=_collection_name(bucket), metadata={"hnsw:space": "cosine"}
        )

    def buckets(self) -> list[str]:
        out = []
        for c in self.client.list_collections():
            if c.name.startswith(COLLECTION_PREFIX):
                out.append(c.name[len(COLLECTION_PREFIX):])
        return out

    def count(self, bucket: str) -> int:
        try:
            return self._collection(bucket).count()
        except Exception:
            return 0

    def reset(self, bucket: Optional[str] = None) -> None:
        targets = [bucket] if bucket else self.buckets()
        for b in targets:
            try:
                self.client.delete_collection(_collection_name(b))
            except Exception:
                pass

    # ---------- indexing ----------
    def index_documents(
        self,
        db: Database,
        embedder: Embedder,
        buckets: Optional[list[str]] = None,
        only_unindexed: bool = True,
        batch_size: int = 256,
    ) -> dict[str, int]:
        """Chunk + embed + upsert. Returns chunks-added count per bucket."""
        added: dict[str, int] = {}
        target_buckets = buckets or [d for d in {x.kb_bucket.value for x in db.iter_documents()}]
        for bucket in target_buckets:
            col = self._collection(bucket)
            buf_ids, buf_docs, buf_meta, indexed_doc_ids = [], [], [], []

            def flush():
                if not buf_ids:
                    return 0
                vecs = embedder.embed_passages(buf_docs)
                col.upsert(ids=buf_ids, embeddings=vecs, documents=buf_docs, metadatas=buf_meta)
                n = len(buf_ids)
                buf_ids.clear(); buf_docs.clear(); buf_meta.clear()
                return n

            for doc in db.iter_documents(bucket=bucket, only_unindexed=only_unindexed):
                for ch in chunk_document(doc):
                    buf_ids.append(ch.chunk_id)
                    buf_docs.append(ch.text)
                    buf_meta.append({
                        "doc_id": ch.doc_id,
                        "chunk_index": ch.chunk_index,
                        "kb_bucket": ch.kb_bucket.value,
                        "sub_bucket": ch.sub_bucket or "",
                        "source": ch.source,
                        "doc_type": ch.doc_type,
                        "title": ch.title,
                        "publication_ts": ch.publication_ts or 0,
                        "is_stale": bool(ch.is_stale),
                        "storage_mode": ch.storage_mode,
                    })
                indexed_doc_ids.append(doc.doc_id)
                if len(buf_ids) >= batch_size:
                    added[bucket] = added.get(bucket, 0) + flush()
                if len(indexed_doc_ids) >= 500:
                    db.mark_indexed(indexed_doc_ids); db.conn.commit(); indexed_doc_ids = []

            added[bucket] = added.get(bucket, 0) + flush()
            if indexed_doc_ids:
                db.mark_indexed(indexed_doc_ids); db.conn.commit()
        return added

    # ---------- search ----------
    def search(
        self,
        bucket: str,
        query_embedding: list[float],
        top_k: int = 10,
        sub_buckets: Optional[list[str]] = None,
        date_from_ts: Optional[int] = None,
        date_to_ts: Optional[int] = None,
        exclude_stale: bool = True,
        oversample: int = 1,
    ) -> list[dict]:
        """Search a single bucket collection with metadata pre-filters."""
        if bucket not in self.buckets():
            return []
        col = self._collection(bucket)

        conds: list[dict] = []
        if exclude_stale:
            conds.append({"is_stale": False})
        if sub_buckets:
            conds.append({"sub_bucket": {"$in": list(sub_buckets)}})
        if date_from_ts is not None:
            conds.append({"publication_ts": {"$gte": date_from_ts}})
        if date_to_ts is not None:
            conds.append({"publication_ts": {"$lte": date_to_ts}})
        where = None if not conds else (conds[0] if len(conds) == 1 else {"$and": conds})

        res = col.query(
            query_embeddings=[query_embedding],
            n_results=max(1, top_k * oversample),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        out: list[dict] = []
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            out.append({
                "chunk_id": cid,
                "text": text,
                "metadata": meta,
                "distance": dist,
                "score": 1.0 - dist,  # cosine distance -> similarity
            })
        return out
