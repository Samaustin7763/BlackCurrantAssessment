"""ArXiv connector (Research bucket). Atom API, abstract-only storage.

Update cadence: daily (declared in sources.yaml). Fetch strategy: per-category
descending by submittedDate, optionally bounded by a submittedDate range for backfills.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Iterator, Optional
from urllib.parse import urlencode

import feedparser

from ..schema import Document, StorageMode
from .base import BaseConnector

API = "https://export.arxiv.org/api/query"

# ArXiv category -> human domain tag (used for sub_bucket + domain_tags).
CATEGORY_LABELS = {
    "eess.SY": "power-systems-control",
    "eess.SP": "signal-processing",
    "cs.AI": "artificial-intelligence",
    "cs.LG": "machine-learning",
    "stat.ML": "machine-learning",
    "cs.DC": "distributed-systems",
    "cs.AR": "hardware-architecture",
    "cs.NI": "networking",
    "physics.app-ph": "applied-physics",
    "cond-mat.mtrl-sci": "materials-science",
}


def _arxiv_dt(value: str) -> Optional[date]:
    try:
        return datetime.strptime(value[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


class ArxivConnector(BaseConnector):
    name = "arxiv"

    def fetch(self, since: Optional[date], until: Optional[date]) -> Iterator[Document]:
        cats = self.cfg.fetch.get("categories", [])
        max_per = int(self.cfg.fetch.get("max_per_category", 1000))
        page = int(self.cfg.fetch.get("page_size", 200))
        for cat in cats:
            yield from self._fetch_category(cat, max_per, page, since, until)

    def _fetch_category(
        self, cat: str, max_per: int, page: int, since: Optional[date], until: Optional[date]
    ) -> Iterator[Document]:
        search = f"cat:{cat}"
        if since or until:
            lo = (since or date(1991, 1, 1)).strftime("%Y%m%d") + "0000"
            hi = (until or date.today()).strftime("%Y%m%d") + "2359"
            search += f" AND submittedDate:[{lo} TO {hi}]"

        fetched = 0
        start = 0
        while fetched < max_per:
            want = min(page, max_per - fetched)
            url = f"{API}?" + urlencode({
                "search_query": search,
                "start": start,
                "max_results": want,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            })
            resp = self.http.get(url)
            feed = feedparser.parse(resp.text)
            entries = feed.entries
            if not entries:
                break
            for e in entries:
                doc = self._to_doc(e, cat)
                if doc:
                    yield doc
            fetched += len(entries)
            start += len(entries)
            if len(entries) < want:
                break

    def _to_doc(self, e, cat: str) -> Optional[Document]:
        raw_id = e.get("id", "")          # http://arxiv.org/abs/2401.12345v2
        if "abs/" not in raw_id:
            return None
        tail = raw_id.split("abs/")[-1]
        version = "1"
        if "v" in tail.rsplit("/", 1)[-1]:
            base, _, v = tail.rpartition("v")
            if v.isdigit():
                tail, version = base, v
        arxiv_id = tail
        doi = e.get("arxiv_doi")
        tags = [t.get("term") for t in e.get("tags", []) if t.get("term")]
        domain = sorted({CATEGORY_LABELS.get(t, t) for t in tags if t in CATEGORY_LABELS})
        return Document(
            doc_id=f"arxiv:{arxiv_id}",
            canonical_url=f"https://arxiv.org/abs/{arxiv_id}",
            source="arxiv",
            doc_type="paper",
            kb_bucket="research",
            sub_bucket=CATEGORY_LABELS.get(cat, cat),
            publication_date=_arxiv_dt(e.get("published", "")),
            title=" ".join(e.get("title", "").split()),
            abstract=" ".join(e.get("summary", "").split()) or None,
            storage_mode=StorageMode.abstract_only,
            domain_tags=domain or [cat],
            arxiv_id=arxiv_id,
            doi=doi,
            version=version,
        )
