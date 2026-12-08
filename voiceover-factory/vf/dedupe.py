from __future__ import annotations

import re
from pathlib import Path

from .db import DB, DONE, NEEDS_REVIEW, SCRIPT_READY, SCRIPTING, VOICING
from .textprep import normalize_topic


def _tokens(s: str) -> set[str]:
    return set(normalize_topic(s).split())


def topic_similarity(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def find_duplicate_topic(db: DB, channel_id: str, topic: str, threshold: float,
                         scope_all_channels: bool = False) -> tuple[int, str, float] | None:
    best: tuple[int, str, float] | None = None
    for v in db.list_videos(None if scope_all_channels else channel_id):
        if v["status"] == "skipped_duplicate":
            continue
        s = 1.0 if v["topic_norm"] == normalize_topic(topic) else topic_similarity(v["topic"], topic)
        if s >= threshold and (best is None or s > best[2]):
            best = (v["id"], v["topic"], s)
    return best


def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def script_similarity(a: str, b: str) -> float:
    """Share of the smaller script's 5-word sequences that also appear in the other."""
    sa, sb = shingles(a), shingles(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def find_similar_script(db: DB, channel_id: str, video_id: int, text: str,
                        threshold: float) -> tuple[int, str, float] | None:
    best: tuple[int, str, float] | None = None
    for v in db.list_videos(channel_id):
        if v["id"] == video_id or not v["script_path"]:
            continue
        if v["status"] not in (SCRIPT_READY, VOICING, DONE, NEEDS_REVIEW, SCRIPTING):
            continue
        p = Path(v["script_path"])
        if not p.exists():
            continue
        s = script_similarity(text, p.read_text(encoding="utf-8", errors="ignore"))
        if s >= threshold and (best is None or s > best[2]):
            best = (v["id"], v["topic"], s)
    return best
