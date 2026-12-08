"""Pick a reference video from a channel's host library, with no manual step.

Layout: one folder per channel, containing that host's 16:9 clips (mp4/mov/mkv/webm/m4v). A clip is eligible when
it is 16:9 and at least as long as the voiceover (plus a small margin). Among eligible clips, the least-used one is
chosen (ties broken by file name) so consecutive scenes don't all reuse the same body language. Usage counts live
in <library>/.usage.json and are only updated after a job was actually submitted.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .media import VIDEO_EXT, MediaError, check_reference_video

USAGE_FILE = ".usage.json"


def _usage(library: Path) -> dict:
    p = Path(library) / USAGE_FILE
    return json.loads(p.read_text()) if p.exists() else {}


def eligible(library: Path, seconds: float) -> tuple[list[Path], dict[str, str]]:
    ok, rejected = [], {}
    for p in sorted(Path(library).iterdir()):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXT:
            continue
        try:
            check_reference_video(p, seconds)
            ok.append(p)
        except MediaError as e:
            rejected[p.name] = str(e)
    return ok, rejected


def select_reference(library: Path, seconds: float) -> Path:
    library = Path(library)
    if not library.is_dir():
        raise MediaError(f"Host library folder not found: {library}")
    ok, rejected = eligible(library, seconds)
    if not ok:
        detail = "; ".join(f"{k}: {v}" for k, v in rejected.items()) or "no video files"
        raise MediaError(f"No usable reference video in {library} for a {seconds:g} s voiceover ({detail})")
    use = _usage(library)
    return min(ok, key=lambda p: (use.get(p.name, 0), p.name))


def record_use(library: Path, clip: Path) -> None:
    library = Path(library)
    use = _usage(library)
    use[clip.name] = use.get(clip.name, 0) + 1
    p = library / USAGE_FILE
    tmp = p.with_name(p.name + f".{os.getpid()}.part")
    tmp.write_text(json.dumps(use, indent=2))
    os.replace(tmp, p)
