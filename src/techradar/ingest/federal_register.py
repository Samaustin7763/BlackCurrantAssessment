"""Federal Register connector (Regulatory bucket).

The Federal Register API (federalregister.gov/api/v1) is a free, public-domain US-gov
JSON API. It exposes the regulatory lifecycle this assessment cares about: document type
(Proposed Rule -> Rule), effective dates, regulation id numbers (RIN) for supersession,
and `correction_of` pointers. We pull FERC + DOE energy documents.

Storage policy: final/proposed RULES -> full_text (fetched from raw_text_url, capped);
NOTICES -> abstract_only; nothing usable -> hyperlink_only. Demonstrates all three modes.
"""
from __future__ import annotations

from datetime import date
from typing import Iterator, Optional

from ..schema import Document, StorageMode
from .base import BaseConnector

API = "https://www.federalregister.gov/api/v1/documents.json"
MAX_FULLTEXT_CHARS = 40_000

TYPE_MAP = {
    "Rule": ("rule", StorageMode.full_text),
    "Proposed Rule": ("proposed_rule", StorageMode.full_text),
    "Notice": ("notice", StorageMode.abstract_only),
    "Presidential Document": ("notice", StorageMode.abstract_only),
}
FIELDS = [
    "document_number", "title", "type", "abstract", "publication_date", "effective_on",
    "html_url", "pdf_url", "raw_text_url", "agencies", "docket_ids",
    "regulation_id_numbers", "citation", "correction_of", "action",
]


def _d(value) -> Optional[date]:
    try:
        return date.fromisoformat(str(value)[:10])
    except (ValueError, TypeError):
        return None


class FederalRegisterConnector(BaseConnector):
    name = "federal_register"

    def fetch(self, since: Optional[date], until: Optional[date]) -> Iterator[Document]:
        agencies = self.cfg.fetch.get("agencies", [])
        types = self.cfg.fetch.get("doc_types", ["RULE", "PRORULE", "NOTICE"])
        max_results = int(self.cfg.fetch.get("max_results", 500))
        per_page = int(self.cfg.fetch.get("page_size", 100))

        params: list[tuple[str, str]] = [("per_page", str(min(per_page, max_results)))]
        for a in agencies:
            params.append(("conditions[agencies][]", a))
        for t in types:
            params.append(("conditions[type][]", t))
        for f in FIELDS:
            params.append(("fields[]", f))
        if since:
            params.append(("conditions[publication_date][gte]", since.isoformat()))
        if until:
            params.append(("conditions[publication_date][lte]", until.isoformat()))

        fetched, page = 0, 1
        while fetched < max_results:
            page_params = params + [("page", str(page))]
            resp = self.http.get(API, params=page_params)
            if resp.status_code != 200:
                break
            data = resp.json()
            results = data.get("results", [])
            if not results:
                break
            for rec in results:
                doc = self._to_doc(rec)
                if doc:
                    yield doc
            fetched += len(results)
            page += 1
            if page > data.get("total_pages", 1):
                break

    def _fetch_raw_text(self, url: Optional[str]) -> Optional[str]:
        if not url:
            return None
        try:
            r = self.http.get(url)
            if r.status_code == 200 and r.text:
                return " ".join(r.text.split())[:MAX_FULLTEXT_CHARS]
        except Exception:
            return None
        return None

    def _to_doc(self, rec: dict) -> Optional[Document]:
        num = rec.get("document_number")
        title = " ".join(str(rec.get("title", "")).split())
        if not num or not title:
            return None

        doc_type, want_mode = TYPE_MAP.get(rec.get("type", ""), ("notice", StorageMode.abstract_only))
        agencies = rec.get("agencies") or []
        agency_slug = (agencies[0].get("slug") if agencies and agencies[0] else None) or "regulatory"
        rins = rec.get("regulation_id_numbers") or []
        dockets = rec.get("docket_ids") or []
        docket = (rins[0] if rins else (dockets[0] if dockets else None))

        abstract = rec.get("abstract")
        abstract = " ".join(str(abstract).split()) if abstract else None

        full_text = None
        storage_mode = want_mode
        if want_mode == StorageMode.full_text:
            full_text = self._fetch_raw_text(rec.get("raw_text_url"))
            if not full_text:
                storage_mode = StorageMode.abstract_only if abstract else StorageMode.hyperlink_only
        elif not abstract:
            storage_mode = StorageMode.hyperlink_only

        tags = [agency_slug]
        if rec.get("correction_of"):
            tags.append("correction")
        if rec.get("action"):
            tags.append(" ".join(str(rec["action"]).split())[:60].lower())

        return Document(
            doc_id=f"fedreg:{num}",
            canonical_url=rec.get("html_url") or f"https://www.federalregister.gov/d/{num}",
            source="federal_register",
            doc_type=doc_type,
            kb_bucket="regulatory",
            sub_bucket=agency_slug,
            publication_date=_d(rec.get("publication_date")),
            effective_start=_d(rec.get("effective_on")),
            title=title,
            abstract=abstract,
            full_text=full_text,
            storage_mode=storage_mode,
            domain_tags=tags,
            docket=docket,
        )
