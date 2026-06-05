"""GitHub connector (Practitioner bucket).

Public repositories matching energy-systems / AI-infrastructure topics, stored
abstract-only (description + topics + language). Optional GITHUB_TOKEN raises the
search rate limit from 10 to 30 requests/min; without it we pace at ~7s/request.

Update cadence: weekly. publication_date = repo creation date; we also track last push.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Iterator, Optional

from ..config import env
from ..schema import Document, StorageMode
from .base import BaseConnector

API = "https://api.github.com/search/repositories"


def _d(value) -> Optional[date]:
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


class GithubConnector(BaseConnector):
    name = "github"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.http.s.headers.update({"Accept": "application/vnd.github+json"})
        token = env("GITHUB_TOKEN")
        if token:
            self.http.s.headers.update({"Authorization": f"Bearer {token}"})
        else:
            # unauthenticated search is heavily limited — pace conservatively
            self.http.delay = max(self.http.delay, 7.0)

    def fetch(self, since: Optional[date], until: Optional[date]) -> Iterator[Document]:
        queries = self.cfg.fetch.get("queries", [])
        max_per = int(self.cfg.fetch.get("max_per_query", 150))
        per_page = min(int(self.cfg.fetch.get("page_size", 100)), 100)
        for q in queries:
            yield from self._fetch_query(q, max_per, per_page, since, until)

    def _fetch_query(self, q: str, max_per: int, per_page: int,
                     since: Optional[date], until: Optional[date]) -> Iterator[Document]:
        # GitHub supports created:>=DATE qualifiers directly in the query string.
        query = q
        if since:
            query += f" created:>={since.isoformat()}"
        fetched, page = 0, 1
        while fetched < max_per:
            params = {"q": query, "sort": "stars", "order": "desc",
                      "per_page": min(per_page, max_per - fetched), "page": page}
            resp = self.http.get(API, params=params)
            if resp.status_code != 200:
                break
            items = resp.json().get("items", [])
            if not items:
                break
            for it in items:
                doc = self._to_doc(it, q)
                if doc:
                    yield doc
            fetched += len(items)
            page += 1
            if len(items) < params["per_page"] or page > 10:  # search caps at 1000 results
                break

    def _to_doc(self, repo: dict, query: str) -> Optional[Document]:
        full = repo.get("full_name")
        if not full:
            return None
        desc = repo.get("description") or ""
        topics = repo.get("topics") or []
        lang = repo.get("language")
        # Compose an abstract from the practitioner signal available without extra calls.
        parts = [desc]
        if topics:
            parts.append("Topics: " + ", ".join(topics))
        if lang:
            parts.append(f"Language: {lang}")
        parts.append(f"Stars: {repo.get('stargazers_count', 0)}")
        abstract = " | ".join(p for p in parts if p) or None

        tags = list(topics)
        if lang:
            tags.append(lang.lower())
        tags.append(query.replace(" ", "-"))

        return Document(
            doc_id=f"github:{full}",
            canonical_url=repo.get("html_url", f"https://github.com/{full}"),
            source="github",
            doc_type="repository",
            kb_bucket="practitioner",
            sub_bucket="open-source-tool",
            publication_date=_d(repo.get("created_at")),
            last_checked_date=datetime.now().astimezone(),
            title=full + (f" — {desc[:80]}" if desc else ""),
            abstract=abstract,
            storage_mode=StorageMode.abstract_only,
            domain_tags=tags[:12],
        )
