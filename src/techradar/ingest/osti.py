"""DOE OSTI connector (Research bucket). JSON API, abstract-only storage.

Cross-source dedup with ArXiv happens via DOI in the pipeline. Update cadence: weekly.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Iterator, Optional

from ..schema import Document, StorageMode
from .base import BaseConnector

API = "https://www.osti.gov/api/v1/records"


def _parse_date(value) -> Optional[date]:
    if not value:
        return None
    s = str(value)
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y"):
        try:
            return datetime.strptime(s[: len(fmt) + 4], fmt).date()
        except ValueError:
            continue
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


class OstiConnector(BaseConnector):
    name = "osti"

    def fetch(self, since: Optional[date], until: Optional[date]) -> Iterator[Document]:
        queries = self.cfg.fetch.get("queries", [])
        max_per = int(self.cfg.fetch.get("max_per_query", 300))
        rows = int(self.cfg.fetch.get("page_size", 100))
        for q in queries:
            yield from self._fetch_query(q, max_per, rows, since, until)

    def _fetch_query(
        self, q: str, max_per: int, rows: int, since: Optional[date], until: Optional[date]
    ) -> Iterator[Document]:
        fetched, page = 0, 1
        while fetched < max_per:
            params = {"q": q, "rows": min(rows, max_per - fetched), "page": page}
            if since:
                params["publication_date_start"] = since.strftime("%m/%d/%Y")
            if until:
                params["publication_date_end"] = until.strftime("%m/%d/%Y")
            resp = self.http.get(API, params=params, headers={"Accept": "application/json"})
            if resp.status_code != 200:
                break
            try:
                records = resp.json()
            except ValueError:
                break
            if not records:
                break
            for rec in records:
                doc = self._to_doc(rec, q)
                if doc:
                    yield doc
            n = len(records)
            fetched += n
            page += 1
            if n < params["rows"]:
                break

    def _to_doc(self, rec: dict, query: str) -> Optional[Document]:
        osti_id = str(rec.get("osti_id") or rec.get("id") or "").strip()
        if not osti_id:
            return None
        title = " ".join(str(rec.get("title", "")).split())
        if not title:
            return None
        desc = rec.get("description") or rec.get("abstract")
        doi = rec.get("doi") or rec.get("doi_input")
        return Document(
            doc_id=f"osti:{osti_id}",
            canonical_url=f"https://www.osti.gov/biblio/{osti_id}",
            source="osti",
            doc_type="report",
            kb_bucket="research",
            sub_bucket="doe-technical-report",
            publication_date=_parse_date(rec.get("publication_date")),
            title=title,
            abstract=" ".join(str(desc).split()) if desc else None,
            storage_mode=StorageMode.abstract_only,
            domain_tags=[query.replace(" ", "-")],
            osti_id=osti_id,
            doi=str(doi) if doi else None,
        )
