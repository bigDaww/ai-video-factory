from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

# The only model this app will ever send. Other HeyGen voice models are charged.
FREE_MODEL = "heygen-voice-1-turbo-free"

# HeyGen documents the offer as "free until November 30, 2026" without a time zone.
# Default to the earliest possible end (end of Nov 30 in UTC+14) so we stop early, not late.
DEFAULT_DEADLINE = "2026-11-30T23:59:59+14:00"

HEYGEN_MAX_CHARS = 10_000  # documented per-request limit
HEYGEN_DOCUMENTED_RPM = 30  # documented per workspace member
MAX_CONCURRENCY = 4  # this app's own safety cap, not a HeyGen figure

_SENSITIVE_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)", re.I)


def secret_values() -> list[str]:
    return [v for k, v in os.environ.items() if _SENSITIVE_NAME.search(k) and len(v) >= 8]


def redact(text: object) -> str:
    s = str(text)
    for v in sorted(secret_values(), key=len, reverse=True):
        s = s.replace(v, "***")
    s = re.sub(r"(?i)(x-api-key|authorization)\s*[:=]\s*\S+", r"\1: ***", s)
    return s


@dataclass
class Settings:
    root: Path
    data_dir: Path
    heygen_base_url: str
    deadline: datetime
    enforce_deadline: bool
    rpm: int
    max_chars: int
    max_attempts: int
    gap_ms: int
    fade_ms: int
    topic_dup_threshold: float
    script_dup_threshold: float

    @property
    def db_path(self) -> Path:
        return self.data_dir / "vf.db"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def heygen_api_key(self) -> str | None:
        return os.environ.get("HEYGEN_API_KEY") or None

    def time_left(self) -> timedelta:
        return self.deadline - datetime.now(timezone.utc)

    @classmethod
    def load(cls, root: Path | None = None, data_dir: Path | None = None) -> "Settings":
        root = Path(root or ROOT)
        load_dotenv(root / ".env", override=False)
        data = Path(data_dir or os.environ.get("VF_DATA_DIR") or root / "data")
        deadline = datetime.fromisoformat(os.environ.get("VF_PROMO_DEADLINE", DEFAULT_DEADLINE))
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        rpm = int(os.environ.get("VF_RPM", "20"))
        max_chars = int(os.environ.get("VF_MAX_CHARS", "9000"))
        return cls(
            root=root,
            data_dir=data,
            heygen_base_url=os.environ.get("HEYGEN_BASE_URL", "https://api.heygen.com").rstrip("/"),
            deadline=deadline,
            enforce_deadline=os.environ.get("VF_ENFORCE_DEADLINE", "true").lower() != "false",
            rpm=max(1, min(rpm, HEYGEN_DOCUMENTED_RPM)),
            max_chars=max(500, min(max_chars, HEYGEN_MAX_CHARS)),
            max_attempts=int(os.environ.get("VF_MAX_ATTEMPTS", "6")),
            gap_ms=int(os.environ.get("VF_GAP_MS", "150")),
            fade_ms=int(os.environ.get("VF_FADE_MS", "15")),
            topic_dup_threshold=float(os.environ.get("VF_TOPIC_DUP_THRESHOLD", "0.8")),
            script_dup_threshold=float(os.environ.get("VF_SCRIPT_DUP_THRESHOLD", "0.2")),
        )
