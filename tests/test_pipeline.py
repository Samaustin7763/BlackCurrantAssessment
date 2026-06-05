"""Invariant tests for the pipeline's correctness guarantees: idempotency, cross-source
dedup, chunking-by-type, and regulatory staleness/supersession. These are deliberately
fast (no embedding model / no network) — they pin the behaviors the rubric calls out."""
from __future__ import annotations

from datetime import date

import pytest

from techradar.db import Database
from techradar.ingest.staleness import detect_staleness
from techradar.rag.chunk import chunk_document
from techradar.schema import Document, StorageMode


@pytest.fixture
def db(tmp_path):
    d = Database(path=tmp_path / "t.db")
    yield d
    d.close()


def _doc(**kw) -> Document:
    base = dict(
        doc_id="arxiv:1", canonical_url="https://arxiv.org/abs/1", source="arxiv",
        doc_type="paper", kb_bucket="research", title="A grid control method",
        abstract="An abstract about inverters.", storage_mode=StorageMode.abstract_only,
    )
    base.update(kw)
    return Document(**base)


def test_reingest_identical_is_skipped(db):
    assert db.upsert_document(_doc()) == "new"
    # Byte-identical re-fetch must produce zero new records.
    assert db.upsert_document(_doc()) == "skipped"
    assert db.total_docs() == 1


def test_changed_content_is_updated(db):
    db.upsert_document(_doc())
    assert db.upsert_document(_doc(abstract="A different abstract.")) == "updated"
    assert db.total_docs() == 1


def test_cross_source_dedup_by_doi(db):
    db.upsert_document(_doc(doc_id="arxiv:1", doi="10.1000/x"))
    dup = _doc(doc_id="osti:2", source="osti", canonical_url="https://osti.gov/2", doi="10.1000/x")
    assert db.upsert_document(dup) == "duplicate"
    assert db.total_docs() == 1


def test_title_similarity_fallback_dedup(db):
    db.upsert_document(_doc(doc_id="arxiv:1", title="Deep learning for voltage control in grids"))
    near = _doc(doc_id="osti:9", source="osti", canonical_url="https://osti.gov/9",
                title="Deep Learning for Voltage Control in Grids")
    assert db.upsert_document(near) == "duplicate"


def test_chunking_varies_by_type():
    abs = _doc(storage_mode=StorageMode.abstract_only, abstract="short text")
    assert len(chunk_document(abs)) == 1

    long_text = " ".join(["clause"] * 4000)
    full = _doc(doc_id="fedreg:1", source="federal_register", kb_bucket="regulatory",
                doc_type="rule", storage_mode=StorageMode.full_text, full_text=long_text)
    assert len(chunk_document(full)) > 1


def test_regulatory_supersession_marks_stale(db):
    old = _doc(doc_id="fedreg:A", source="federal_register", canonical_url="https://fr/A",
               kb_bucket="regulatory", doc_type="proposed_rule", docket="RIN-1",
               publication_date=date(2022, 1, 1), title="Proposed rule on interconnection")
    new = _doc(doc_id="fedreg:B", source="federal_register", canonical_url="https://fr/B",
               kb_bucket="regulatory", doc_type="rule", docket="RIN-1",
               publication_date=date(2023, 1, 1), title="Final rule on interconnection")
    db.upsert_document(old)
    db.upsert_document(new)

    report = detect_staleness(db, today=date(2024, 1, 1))
    assert report.newly_flagged >= 1
    refreshed = db.get_document("fedreg:A")
    assert refreshed.is_stale is True
    assert refreshed.superseded_by == "fedreg:B"
    assert db.get_document("fedreg:B").is_stale is False


def test_effective_period_ended_marks_stale(db):
    expired = _doc(doc_id="fedreg:C", source="federal_register", canonical_url="https://fr/C",
                   kb_bucket="regulatory", doc_type="rule",
                   effective_end=date(2020, 1, 1), title="An expired order")
    db.upsert_document(expired)
    detect_staleness(db, today=date(2024, 1, 1))
    assert db.get_document("fedreg:C").is_stale is True
