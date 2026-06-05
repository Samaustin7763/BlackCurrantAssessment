"""Web-search fallback for the KB-vs-web hybrid policy.

Deliberately thin: the architectural point is the *decision* (when to leave the KB) and
the *logging* (recording the resolution path), not a full web-RAG subsystem. Disabled by
default; enable with TECHRADAR_WEB_FALLBACK=1 and `pip install .[web]`.
"""
from __future__ import annotations

from ..config import env_bool


def web_enabled() -> bool:
    return env_bool("TECHRADAR_WEB_FALLBACK", False)


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Return [{title, url, snippet, source='web'}]. Empty list if unavailable."""
    if not web_enabled():
        return []
    try:
        from ddgs import DDGS
    except ImportError:
        return []
    out: list[dict] = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                out.append({
                    "title": r.get("title", ""),
                    "url": r.get("href") or r.get("url", ""),
                    "snippet": r.get("body", ""),
                    "source": "web",
                })
    except Exception:
        return []
    return out
