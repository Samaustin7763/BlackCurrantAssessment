"""Connector contract + a polite HTTP session shared by all sources."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import date
from typing import Iterator, Optional

import requests

from ..config import SourceConfig
from ..schema import Document

USER_AGENT = "TechRadarAgent/0.1 (research take-home; contact: local)"


class RateLimitedSession:
    """A requests session that sleeps `delay` seconds between calls (per source)."""

    def __init__(self, delay: float):
        self.delay = delay
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": USER_AGENT})
        self._last = 0.0

    def get(self, url: str, max_retries: int = 5, **kw) -> requests.Response:
        kw.setdefault("timeout", 90)
        backoff = max(self.delay, 3.0)
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                resp = self.s.get(url, **kw)
                self._last = time.monotonic()
                # Retry on transient throttling / server errors.
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(backoff * (attempt + 1))
                    continue
                return resp
            except (requests.Timeout, requests.ConnectionError) as e:
                last_exc = e
                self._last = time.monotonic()
                time.sleep(backoff * (attempt + 1))
        if last_exc:
            raise last_exc
        return resp  # last response (e.g. persistent 429) — caller handles status


class BaseConnector(ABC):
    """Subclass per source. `fetch` yields normalized Documents for a date window.

    Connectors never touch the DB — the pipeline owns dedup/persistence so the
    same idempotency rules apply uniformly to every source.
    """

    name: str = "base"

    def __init__(self, cfg: SourceConfig):
        self.cfg = cfg
        self.http = RateLimitedSession(cfg.request_delay_seconds)

    @abstractmethod
    def fetch(self, since: Optional[date], until: Optional[date]) -> Iterator[Document]:
        ...
