"""Typed knowledge-base schema.

Every document conforms to `Document`; every retrievable unit to `Chunk`. Chunks
intentionally duplicate their parent's bucket metadata so retrieval can pre-filter
by bucket at the index level (see rag/index.py) instead of post-filtering.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Bucket(str, Enum):
    research = "research"
    regulatory = "regulatory"
    practitioner = "practitioner"


class StorageMode(str, Enum):
    full_text = "full_text"
    abstract_only = "abstract_only"
    hyperlink_only = "hyperlink_only"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def normalize_text(s: Optional[str]) -> str:
    """Lowercase, collapse whitespace — used for hashing and title-similarity dedup."""
    if not s:
        return ""
    return re.sub(r"\s+", " ", s).strip().lower()


class Document(BaseModel):
    # --- identity ---
    doc_id: str                       # stable, deterministic: "{source}:{native_id}"
    canonical_url: str
    source: str                       # arxiv | osti | federal_register
    doc_type: str                     # paper | report | rule | proposed_rule | notice
    kb_bucket: Bucket
    sub_bucket: Optional[str] = None  # e.g. arxiv category, issuing agency

    # --- lifecycle dates ---
    publication_date: Optional[date] = None
    fetch_date: datetime = Field(default_factory=utcnow)
    last_checked_date: datetime = Field(default_factory=utcnow)
    effective_start: Optional[date] = None
    effective_end: Optional[date] = None

    # --- content ---
    title: str
    abstract: Optional[str] = None
    full_text: Optional[str] = None
    storage_mode: StorageMode = StorageMode.abstract_only
    domain_tags: list[str] = Field(default_factory=list)

    # --- source-specific identifiers ---
    arxiv_id: Optional[str] = None
    doi: Optional[str] = None
    osti_id: Optional[str] = None
    docket: Optional[str] = None      # regulatory docket / RIN

    # --- versioning & staleness ---
    version: str = "1"
    superseded_by: Optional[str] = None   # doc_id of the document that replaces this one
    is_stale: bool = False
    stale_reason: Optional[str] = None

    # --- integrity ---
    content_hash: Optional[str] = None

    def compute_content_hash(self) -> str:
        """Hash of the canonical content fields. A byte-identical re-fetch yields the
        same hash → the pipeline skips it. Excludes fetch/last_checked timestamps."""
        basis = "".join([
            self.doc_id,
            self.version,
            normalize_text(self.title),
            normalize_text(self.abstract),
            normalize_text(self.full_text),
            self.canonical_url,
            self.superseded_by or "",
            "1" if self.is_stale else "0",
        ])
        return hashlib.sha256(basis.encode("utf-8")).hexdigest()

    @property
    def natural_key(self) -> str:
        """URL + version — identifies the same logical record across re-fetches."""
        return f"{self.canonical_url}@@{self.version}"

    def retrievable_text(self) -> str:
        """Text used for embedding/chunking, honoring storage mode."""
        if self.storage_mode == StorageMode.full_text and self.full_text:
            return f"{self.title}\n\n{self.full_text}"
        if self.abstract:
            return f"{self.title}\n\n{self.abstract}"
        return self.title


class Chunk(BaseModel):
    chunk_id: str                     # "{doc_id}#{index}"
    doc_id: str
    chunk_index: int
    text: str
    # Inherited parent metadata (enables index-level scoped retrieval):
    kb_bucket: Bucket
    sub_bucket: Optional[str] = None
    source: str = ""
    doc_type: str = ""
    title: str = ""
    publication_ts: Optional[int] = None   # unix seconds, for range pre-filtering
    is_stale: bool = False
    storage_mode: str = StorageMode.abstract_only.value
