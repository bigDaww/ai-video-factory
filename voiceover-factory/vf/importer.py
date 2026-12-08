from __future__ import annotations

import re
from pathlib import Path

from . import db as dbm
from .dedupe import find_duplicate_topic
from .pipeline import Ctx, attach_script
from .textprep import normalize_topic


def parse_topics(text: str) -> list[str]:
    """One topic per line. Blank lines and lines starting with '#' are ignored; list markers are removed."""
    out = []
    for line in text.replace("\ufeff", "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", line).strip()
        if line:
            out.append(line)
    return out


def import_topics(ctx: Ctx, channel_id: str, topics: list[str], *, force: bool = False,
                  all_channels: bool = False) -> dict:
    ctx.db.get_channel(channel_id)  # validates channel exists
    added, skipped = [], []
    for t in topics:
        dup = None if force else find_duplicate_topic(ctx.db, channel_id, t, ctx.s.topic_dup_threshold, all_channels)
        if dup:
            ctx.db.add_video(channel_id, t, status=dbm.SKIPPED_DUP,
                             note=f"Duplicate of video {dup[0]} '{dup[1]}' ({dup[2]:.0%} similar)")
            skipped.append({"topic": t, "duplicate_of": dup[0], "similarity": round(dup[2], 2)})
        else:
            added.append(ctx.db.add_video(channel_id, t))
    ctx.log("INFO", f"Imported topics for '{channel_id}': {len(added)} added, {len(skipped)} duplicates skipped")
    return {"added": added, "skipped": skipped}


def topic_from_script(path: Path, text: str) -> str:
    m = re.search(r"^#\s+(.+)$", text, re.M)
    if m:
        return m.group(1).strip()
    return re.sub(r"[_-]+", " ", path.stem).strip() or path.stem


def import_scripts(ctx: Ctx, channel_id: str, paths: list[Path]) -> list[dict]:
    ctx.db.get_channel(channel_id)
    results = []
    for p in paths:
        p = Path(p)
        text = p.read_text(encoding="utf-8-sig", errors="replace")
        if not text.strip():
            results.append({"file": p.name, "error": "empty file"})
            continue
        topic = topic_from_script(p, text)
        match = next((v for v in ctx.db.list_videos(channel_id, [dbm.QUEUED, dbm.AWAITING_SCRIPT])
                      if v["topic_norm"] == normalize_topic(topic)), None)
        vid = match["id"] if match else ctx.db.add_video(channel_id, topic, status=dbm.AWAITING_SCRIPT,
                                                         source="imported")
        attach_script(ctx, vid, text)
        results.append({"file": p.name, "video_id": vid, "topic": topic, "status": ctx.db.get_video(vid)["status"]})
    return results
