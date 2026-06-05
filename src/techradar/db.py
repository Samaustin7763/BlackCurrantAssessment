"""SQLite metadata store: documents + ingestion run log.

This module owns idempotency: `upsert_document` decides new / updated / skipped /
duplicate by comparing content hashes and natural keys. Chunk *vectors* live in
ChromaDB (rag/index.py); SQLite is the canonical metadata + full-text record.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Iterator, Optional

from .config import DB_PATH
from .schema import Bucket, Document, StorageMode, normalize_text, utcnow

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id            TEXT PRIMARY KEY,
    canonical_url     TEXT NOT NULL,
    source            TEXT NOT NULL,
    doc_type          TEXT NOT NULL,
    kb_bucket         TEXT NOT NULL,
    sub_bucket        TEXT,
    publication_date  TEXT,
    fetch_date        TEXT NOT NULL,
    last_checked_date TEXT NOT NULL,
    effective_start   TEXT,
    effective_end     TEXT,
    title             TEXT NOT NULL,
    abstract          TEXT,
    full_text         TEXT,
    storage_mode      TEXT NOT NULL,
    domain_tags       TEXT NOT NULL DEFAULT '[]',
    arxiv_id          TEXT,
    doi               TEXT,
    osti_id           TEXT,
    docket            TEXT,
    version           TEXT NOT NULL DEFAULT '1',
    superseded_by     TEXT,
    is_stale          INTEGER NOT NULL DEFAULT 0,
    stale_reason      TEXT,
    content_hash      TEXT,
    natural_key       TEXT,
    indexed           INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_docs_bucket   ON documents(kb_bucket);
CREATE INDEX IF NOT EXISTS idx_docs_source   ON documents(source);
CREATE INDEX IF NOT EXISTS idx_docs_doi      ON documents(doi);
CREATE INDEX IF NOT EXISTS idx_docs_arxiv    ON documents(arxiv_id);
CREATE INDEX IF NOT EXISTS idx_docs_docket   ON documents(docket);
CREATE INDEX IF NOT EXISTS idx_docs_stale    ON documents(is_stale);

CREATE TABLE IF NOT EXISTS run_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    source        TEXT NOT NULL,
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    since         TEXT,
    until         TEXT,
    fetched       INTEGER DEFAULT 0,
    new           INTEGER DEFAULT 0,
    updated       INTEGER DEFAULT 0,
    skipped       INTEGER DEFAULT 0,
    duplicate     INTEGER DEFAULT 0,
    failed        INTEGER DEFAULT 0,
    stale_flagged INTEGER DEFAULT 0
);
"""


def _iso(v) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    return str(v)


def _to_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _to_dt(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


class Database:
    def __init__(self, path: Path = DB_PATH):
        self.path = path
        self.conn = sqlite3.connect(str(path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        # WAL + a generous busy timeout so concurrent source ingests don't hit lock errors.
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    # ---------- row <-> model ----------
    def _row_to_doc(self, r: sqlite3.Row) -> Document:
        return Document(
            doc_id=r["doc_id"],
            canonical_url=r["canonical_url"],
            source=r["source"],
            doc_type=r["doc_type"],
            kb_bucket=Bucket(r["kb_bucket"]),
            sub_bucket=r["sub_bucket"],
            publication_date=_to_date(r["publication_date"]),
            fetch_date=_to_dt(r["fetch_date"]) or utcnow(),
            last_checked_date=_to_dt(r["last_checked_date"]) or utcnow(),
            effective_start=_to_date(r["effective_start"]),
            effective_end=_to_date(r["effective_end"]),
            title=r["title"],
            abstract=r["abstract"],
            full_text=r["full_text"],
            storage_mode=StorageMode(r["storage_mode"]),
            domain_tags=json.loads(r["domain_tags"] or "[]"),
            arxiv_id=r["arxiv_id"],
            doi=r["doi"],
            osti_id=r["osti_id"],
            docket=r["docket"],
            version=r["version"],
            superseded_by=r["superseded_by"],
            is_stale=bool(r["is_stale"]),
            stale_reason=r["stale_reason"],
            content_hash=r["content_hash"],
        )

    # ---------- lookups (for dedup) ----------
    def get_document(self, doc_id: str) -> Optional[Document]:
        r = self.conn.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return self._row_to_doc(r) if r else None

    def _find_existing_duplicate(self, d: Document) -> Optional[str]:
        """Cross-source dedup: same DOI or ArXiv ID under a *different* doc_id, else
        a near-identical normalized title. Returns the existing doc_id or None."""
        cur = self.conn
        if d.doi:
            r = cur.execute(
                "SELECT doc_id FROM documents WHERE doi=? AND doc_id<>?", (d.doi, d.doc_id)
            ).fetchone()
            if r:
                return r["doc_id"]
        if d.arxiv_id:
            r = cur.execute(
                "SELECT doc_id FROM documents WHERE arxiv_id=? AND doc_id<>?",
                (d.arxiv_id, d.doc_id),
            ).fetchone()
            if r:
                return r["doc_id"]
        # Title-similarity fallback — CROSS-SOURCE ONLY. Its job is to catch the same
        # work arriving from a different source (e.g. an ArXiv paper also in OSTI). Within
        # one source, distinct records can share a title (e.g. FERC "Combined Notice of
        # Filings"), and the deterministic doc_id already disambiguates re-fetches, so we
        # must NOT title-dedup same-source records.
        from rapidfuzz import fuzz

        norm = normalize_text(d.title)
        if len(norm) < 12:
            return None
        rows = cur.execute(
            "SELECT doc_id, title FROM documents WHERE kb_bucket=? AND source<>? AND doc_id<>?",
            (d.kb_bucket.value, d.source, d.doc_id),
        ).fetchall()
        for r in rows:
            if fuzz.token_sort_ratio(norm, normalize_text(r["title"])) >= 95:
                return r["doc_id"]
        return None

    # ---------- upsert (idempotency core) ----------
    def upsert_document(self, d: Document, dedup: bool = True) -> str:
        """Returns one of: 'new' | 'updated' | 'skipped' | 'duplicate'.

        - skipped   : doc_id already present with an identical content hash (no-op re-fetch)
        - updated   : doc_id present but content changed
        - duplicate : same paper already stored under a different doc_id (cross-source)
        - new       : inserted
        """
        d.content_hash = d.compute_content_hash()
        existing = self.get_document(d.doc_id)

        if existing is not None:
            if existing.content_hash == d.content_hash:
                # Byte-identical: only bump last_checked so freshness stays accurate.
                self.conn.execute(
                    "UPDATE documents SET last_checked_date=? WHERE doc_id=?",
                    (_iso(utcnow()), d.doc_id),
                )
                return "skipped"
            self._write(d, indexed=0)  # content changed -> needs re-index
            return "updated"

        if dedup:
            dup = self._find_existing_duplicate(d)
            if dup is not None:
                self.conn.execute(
                    "UPDATE documents SET last_checked_date=? WHERE doc_id=?",
                    (_iso(utcnow()), dup),
                )
                return "duplicate"

        self._write(d, indexed=0)
        return "new"

    def _write(self, d: Document, indexed: int) -> None:
        self.conn.execute(
            """
            INSERT INTO documents (
                doc_id, canonical_url, source, doc_type, kb_bucket, sub_bucket,
                publication_date, fetch_date, last_checked_date, effective_start, effective_end,
                title, abstract, full_text, storage_mode, domain_tags,
                arxiv_id, doi, osti_id, docket, version, superseded_by,
                is_stale, stale_reason, content_hash, natural_key, indexed
            ) VALUES (?,?,?,?,?,?, ?,?,?,?,?, ?,?,?,?,?, ?,?,?,?,?,?, ?,?,?,?,?)
            ON CONFLICT(doc_id) DO UPDATE SET
                canonical_url=excluded.canonical_url, source=excluded.source,
                doc_type=excluded.doc_type, kb_bucket=excluded.kb_bucket,
                sub_bucket=excluded.sub_bucket, publication_date=excluded.publication_date,
                last_checked_date=excluded.last_checked_date,
                effective_start=excluded.effective_start, effective_end=excluded.effective_end,
                title=excluded.title, abstract=excluded.abstract, full_text=excluded.full_text,
                storage_mode=excluded.storage_mode, domain_tags=excluded.domain_tags,
                arxiv_id=excluded.arxiv_id, doi=excluded.doi, osti_id=excluded.osti_id,
                docket=excluded.docket, version=excluded.version,
                superseded_by=excluded.superseded_by, is_stale=excluded.is_stale,
                stale_reason=excluded.stale_reason, content_hash=excluded.content_hash,
                natural_key=excluded.natural_key, indexed=excluded.indexed
            """,
            (
                d.doc_id, d.canonical_url, d.source, d.doc_type, d.kb_bucket.value, d.sub_bucket,
                _iso(d.publication_date), _iso(d.fetch_date), _iso(d.last_checked_date),
                _iso(d.effective_start), _iso(d.effective_end),
                d.title, d.abstract, d.full_text, d.storage_mode.value, json.dumps(d.domain_tags),
                d.arxiv_id, d.doi, d.osti_id, d.docket, d.version, d.superseded_by,
                int(d.is_stale), d.stale_reason, d.content_hash, d.natural_key, indexed,
            ),
        )

    # ---------- staleness ----------
    def mark_stale(self, doc_id: str, reason: str, superseded_by: Optional[str] = None) -> None:
        self.conn.execute(
            "UPDATE documents SET is_stale=1, stale_reason=?, superseded_by=?, indexed=0 "
            "WHERE doc_id=? AND (is_stale=0 OR IFNULL(stale_reason,'')<>?)",
            (reason, superseded_by, doc_id, reason),
        )

    # ---------- iteration / indexing ----------
    def iter_documents(self, bucket: Optional[str] = None, only_unindexed: bool = False) -> Iterator[Document]:
        q = "SELECT * FROM documents"
        clauses, params = [], []
        if bucket:
            clauses.append("kb_bucket=?")
            params.append(bucket)
        if only_unindexed:
            clauses.append("indexed=0")
        if clauses:
            q += " WHERE " + " AND ".join(clauses)
        for r in self.conn.execute(q, params):
            yield self._row_to_doc(r)

    def mark_indexed(self, doc_ids: Iterable[str]) -> None:
        self.conn.executemany(
            "UPDATE documents SET indexed=1 WHERE doc_id=?", [(i,) for i in doc_ids]
        )

    def all_docs_by_bucket(self) -> dict[str, list[Document]]:
        out: dict[str, list[Document]] = {}
        for d in self.iter_documents():
            out.setdefault(d.kb_bucket.value, []).append(d)
        return out

    # ---------- stats (kb_status) ----------
    def counts_by_bucket(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT kb_bucket, COUNT(*) c FROM documents GROUP BY kb_bucket"
        ).fetchall()
        return {r["kb_bucket"]: r["c"] for r in rows}

    def stale_counts_by_bucket(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT kb_bucket, COUNT(*) c FROM documents WHERE is_stale=1 GROUP BY kb_bucket"
        ).fetchall()
        return {r["kb_bucket"]: r["c"] for r in rows}

    def counts_by_source(self) -> dict[str, int]:
        rows = self.conn.execute(
            "SELECT source, COUNT(*) c FROM documents GROUP BY source"
        ).fetchall()
        return {r["source"]: r["c"] for r in rows}

    def last_fetch_per_source(self) -> dict[str, Optional[str]]:
        rows = self.conn.execute(
            "SELECT source, MAX(finished_at) f FROM run_log GROUP BY source"
        ).fetchall()
        return {r["source"]: r["f"] for r in rows}

    def data_freshness(self) -> Optional[str]:
        r = self.conn.execute("SELECT MAX(last_checked_date) m FROM documents").fetchone()
        return r["m"] if r else None

    def total_docs(self) -> int:
        return self.conn.execute("SELECT COUNT(*) c FROM documents").fetchone()["c"]

    # ---------- run log ----------
    def start_run(self, source: str, since, until) -> int:
        cur = self.conn.execute(
            "INSERT INTO run_log (source, started_at, since, until) VALUES (?,?,?,?)",
            (source, _iso(utcnow()), _iso(since), _iso(until)),
        )
        self.conn.commit()
        return cur.lastrowid

    def finish_run(self, run_id: int, counts: dict[str, int]) -> None:
        self.conn.execute(
            """UPDATE run_log SET finished_at=?, fetched=?, new=?, updated=?, skipped=?,
               duplicate=?, failed=?, stale_flagged=? WHERE id=?""",
            (
                _iso(utcnow()), counts.get("fetched", 0), counts.get("new", 0),
                counts.get("updated", 0), counts.get("skipped", 0), counts.get("duplicate", 0),
                counts.get("failed", 0), counts.get("stale_flagged", 0), run_id,
            ),
        )
        self.conn.commit()
