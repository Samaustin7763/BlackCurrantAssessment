"""Ingestion orchestration: fetch -> dedup/upsert -> staleness -> logged counts.

Re-running against an unchanged upstream source produces zero new records (content
hashing handles byte-identical re-fetches; natural key handles updates). Every run
records fetched/new/updated/skipped/duplicate/failed to the run_log.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional

from tqdm import tqdm

from ..config import SourceConfig, load_sources
from ..db import Database
from .arxiv import ArxivConnector
from .base import BaseConnector
from .federal_register import FederalRegisterConnector
from .github import GithubConnector
from .osti import OstiConnector
from .staleness import StalenessReport, detect_staleness

CONNECTORS: dict[str, type[BaseConnector]] = {
    "arxiv": ArxivConnector,
    "osti": OstiConnector,
    "federal_register": FederalRegisterConnector,
    "github": GithubConnector,
}


@dataclass
class RunCounts:
    source: str
    fetched: int = 0
    new: int = 0
    updated: int = 0
    skipped: int = 0
    duplicate: int = 0
    failed: int = 0

    def as_dict(self) -> dict:
        return {
            "fetched": self.fetched, "new": self.new, "updated": self.updated,
            "skipped": self.skipped, "duplicate": self.duplicate, "failed": self.failed,
        }

    def render(self) -> str:
        return (f"[{self.source}] fetched={self.fetched} new={self.new} "
                f"updated={self.updated} skipped={self.skipped} "
                f"duplicate={self.duplicate} failed={self.failed}")


@dataclass
class IngestResult:
    runs: list[RunCounts] = field(default_factory=list)
    staleness: Optional[StalenessReport] = None


def _default_since(cfg: SourceConfig, since: Optional[date]) -> Optional[date]:
    if since is not None:
        return since
    if cfg.default_lookback_days:
        return date.today() - timedelta(days=cfg.default_lookback_days)
    return None


def ingest_source(
    db: Database,
    cfg: SourceConfig,
    since: Optional[date] = None,
    until: Optional[date] = None,
    dedup: bool = True,
    show_progress: bool = True,
) -> RunCounts:
    connector_cls = CONNECTORS[cfg.connector]
    connector = connector_cls(cfg)
    eff_since = _default_since(cfg, since)
    counts = RunCounts(source=cfg.name)
    run_id = db.start_run(cfg.name, eff_since, until)

    stream = connector.fetch(eff_since, until)
    if show_progress:
        stream = tqdm(stream, desc=f"ingest:{cfg.name}", unit="doc")

    for i, doc in enumerate(stream):
        counts.fetched += 1
        try:
            status = db.upsert_document(doc, dedup=dedup)
            setattr(counts, status, getattr(counts, status) + 1)
        except Exception:
            counts.failed += 1
        if i % 200 == 0:
            db.conn.commit()

    db.conn.commit()
    db.finish_run(run_id, counts.as_dict())
    return counts


def run_ingest(
    sources: Optional[list[str]] = None,
    since: Optional[date] = None,
    until: Optional[date] = None,
    dedup: bool = True,
    db: Optional[Database] = None,
    show_progress: bool = True,
) -> IngestResult:
    own_db = db is None
    db = db or Database()
    registry = load_sources()
    if sources:
        selected = [registry[s] for s in sources if s in registry]
    else:
        selected = [c for c in registry.values() if c.enabled]

    result = IngestResult()
    for cfg in selected:
        counts = ingest_source(db, cfg, since, until, dedup, show_progress)
        result.runs.append(counts)
        print(counts.render())

    result.staleness = detect_staleness(db)
    print(result.staleness.render())

    if own_db:
        db.close()
    return result
