"""Optional research step: Brave Search API plus short page excerpts.

LLM answers are never recorded as sources. Every stored source has a URL, a retrieval time and an
excerpt taken from the fetched page (or the search snippet when the page cannot be fetched).
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass

import httpx

from .models import ResearchSettings
from .util import utcnow

BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"


class ResearchError(Exception):
    def __init__(self, message: str, *, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


@dataclass
class Source:
    title: str
    url: str
    retrieved_at: str
    excerpt: str
    origin: str  # "search" or "notes"

    def to_dict(self) -> dict:
        return asdict(self)


def _html_to_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|noscript|svg|nav|footer|header)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    text = re.sub(r"&nbsp;|&#160;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    return re.sub(r"\s+", " ", text).strip()


def _fetch_excerpt(client: httpx.Client, url: str, max_chars: int = 1500) -> str | None:
    try:
        r = client.get(url, headers={"User-Agent": "Mozilla/5.0 (VoiceoverFactory research)"})
        if r.status_code != 200 or "html" not in r.headers.get("content-type", ""):
            return None
        text = _html_to_text(r.text[:600_000])
        return text[:max_chars] if len(text) > 200 else None
    except Exception:  # noqa: BLE001
        return None


def run_research(topic: str, rs: ResearchSettings, transport: httpx.BaseTransport | None = None) -> list[Source]:
    if rs.mode == "none":
        return []
    if rs.mode == "notes":
        if not rs.notes.strip():
            return []
        return [Source("Channel research notes", "local:channel-notes", utcnow(), rs.notes.strip()[:6000], "notes")]
    key = os.environ.get("BRAVE_API_KEY", "")
    if not key:
        raise ResearchError("Research mode 'search' needs BRAVE_API_KEY in .env", fatal=True)
    query = rs.query_template.format(topic=topic)
    with httpx.Client(timeout=30, transport=transport, follow_redirects=True) as c:
        try:
            r = c.get(BRAVE_URL, params={"q": query, "count": rs.max_sources},
                      headers={"X-Subscription-Token": key, "Accept": "application/json"})
        except httpx.HTTPError as e:
            raise ResearchError(f"Search network error: {type(e).__name__}") from None
        if r.status_code in (401, 403, 422):
            raise ResearchError(f"Search authentication failed (HTTP {r.status_code})", fatal=True)
        if r.status_code == 429:
            raise ResearchError("Search rate limit reached (HTTP 429)")
        if r.status_code != 200:
            raise ResearchError(f"Search failed (HTTP {r.status_code})")
        results = (r.json().get("web") or {}).get("results") or []
        out: list[Source] = []
        for item in results[: rs.max_sources]:
            url = item.get("url", "")
            if not url.startswith("http"):
                continue
            snippet = re.sub(r"<[^>]+>", "", item.get("description", "") or "")
            excerpt = _fetch_excerpt(c, url) or snippet
            out.append(Source(item.get("title", url), url, utcnow(), excerpt, "search"))
    return out
