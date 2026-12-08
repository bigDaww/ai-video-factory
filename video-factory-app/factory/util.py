from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import config  # noqa: F401  (puts vf on sys.path)
from vf.util import atomic_write_bytes, atomic_write_json, atomic_write_text, backoff_delay, slugify, utcnow  # noqa: F401


class NeedsInput(Exception):
    """The project cannot continue until the user supplies something (for example a manual script)."""


class FatalError(Exception):
    """Stops the whole batch (missing credentials, expired free tier, account problems)."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_ts(seconds: float) -> str:
    """YouTube chapter style: M:SS or H:MM:SS."""
    s = int(max(0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"
