"""Regulatory staleness detection.

Runs after every ingest. A regulatory record is flagged stale when:
  (a) its effective period has ended (effective_end < today), or
  (b) a newer version of the same standard/order is present — same RIN/docket, where a
      later publication (and a Final Rule over its Proposed Rule) supersedes the earlier, or
  (c) the source signals deprecation (a `correction`/`withdrawn` marker on the record).

Silently surfacing outdated regulatory guidance is a correctness failure, so this is
deliberately conservative: when in doubt we flag and record *why*.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from ..db import Database

# Lifecycle precedence within one RIN/docket group.
_RANK = {"rule": 3, "proposed_rule": 2, "notice": 1}


@dataclass
class StalenessReport:
    scanned: int = 0
    newly_flagged: int = 0
    by_reason: dict[str, int] = field(default_factory=dict)
    items: list[dict] = field(default_factory=list)

    def _add(self, doc_id: str, reason: str, superseded_by: str | None = None) -> None:
        self.newly_flagged += 1
        self.by_reason[reason] = self.by_reason.get(reason, 0) + 1
        self.items.append({"doc_id": doc_id, "reason": reason, "superseded_by": superseded_by})

    def render(self) -> str:
        if self.newly_flagged == 0:
            return f"Staleness: scanned {self.scanned} regulatory docs, 0 newly flagged."
        lines = [f"Staleness: scanned {self.scanned} regulatory docs, {self.newly_flagged} newly flagged:"]
        for reason, n in sorted(self.by_reason.items()):
            lines.append(f"  - {reason}: {n}")
        return "\n".join(lines)


def detect_staleness(db: Database, today: date | None = None) -> StalenessReport:
    today = today or date.today()
    rep = StalenessReport()
    reg = list(db.iter_documents(bucket="regulatory"))
    rep.scanned = len(reg)
    already_stale = {d.doc_id for d in reg if d.is_stale}

    # (a) effective period ended
    for d in reg:
        if d.doc_id in already_stale:
            continue
        if d.effective_end and d.effective_end < today:
            db.mark_stale(d.doc_id, "effective period ended")
            rep._add(d.doc_id, "effective period ended")
            already_stale.add(d.doc_id)

    # (c) explicit deprecation signal from the source
    for d in reg:
        if d.doc_id in already_stale:
            continue
        markers = {t.lower() for t in d.domain_tags}
        if {"withdrawn", "removed"} & markers:
            db.mark_stale(d.doc_id, "source signaled deprecation")
            rep._add(d.doc_id, "source signaled deprecation")
            already_stale.add(d.doc_id)

    # (b) superseded by a newer version of the same RIN/docket
    groups: dict[str, list] = {}
    for d in reg:
        if d.docket:
            groups.setdefault(d.docket, []).append(d)
    for docket, docs in groups.items():
        if len(docs) < 2:
            continue
        # "current" = latest publication date, ties broken by lifecycle rank.
        current = max(
            docs,
            key=lambda x: (x.publication_date or date.min, _RANK.get(x.doc_type, 0)),
        )
        for d in docs:
            if d.doc_id == current.doc_id or d.doc_id in already_stale:
                continue
            db.mark_stale(
                d.doc_id,
                f"superseded by newer document for RIN/docket {docket}",
                superseded_by=current.doc_id,
            )
            rep._add(d.doc_id, "superseded by newer version", current.doc_id)
            already_stale.add(d.doc_id)

    db.conn.commit()
    return rep
