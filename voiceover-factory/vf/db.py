from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from .models import ChannelConfig
from .textprep import normalize_topic
from .util import utcnow

SCHEMA = """
CREATE TABLE IF NOT EXISTS channels(
  id TEXT PRIMARY KEY, name TEXT, config_json TEXT NOT NULL, created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS videos(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  channel_id TEXT NOT NULL, topic TEXT NOT NULL, topic_norm TEXT NOT NULL,
  status TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'generated',
  failed_stage TEXT, error TEXT, note TEXT,
  out_dir TEXT, script_path TEXT, script_words INTEGER, script_info TEXT,
  duration_s REAL, attempts INTEGER DEFAULT 0, elapsed_s REAL DEFAULT 0,
  created_at TEXT, updated_at TEXT, finished_at TEXT);
CREATE INDEX IF NOT EXISTS idx_videos_status ON videos(status);
CREATE INDEX IF NOT EXISTS idx_videos_channel ON videos(channel_id);
CREATE TABLE IF NOT EXISTS segments(
  video_id INTEGER NOT NULL, idx INTEGER NOT NULL, text_hash TEXT, chars INTEGER,
  status TEXT NOT NULL DEFAULT 'pending', audio_path TEXT, request_id TEXT,
  duration_s REAL, attempts INTEGER DEFAULT 0, elapsed_s REAL, error TEXT,
  PRIMARY KEY(video_id, idx));
CREATE TABLE IF NOT EXISTS logs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, level TEXT, video_id INTEGER, message TEXT);
CREATE TABLE IF NOT EXISTS control(key TEXT PRIMARY KEY, value TEXT);
"""

# Video statuses
QUEUED = "queued"  # topic waiting for a script
SCRIPTING = "scripting"
AWAITING_SCRIPT = "awaiting_script"  # channel uses manual LLM provider: import a script
SCRIPT_READY = "script_ready"  # script saved, waiting for audio
VOICING = "voicing"
DONE = "done"
FAILED = "failed"
NEEDS_REVIEW = "needs_review"  # duplicate script flagged
SKIPPED_DUP = "skipped_duplicate"  # duplicate topic


class DB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            c.executescript(SCHEMA)
            c.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        try:
            yield c
        finally:
            c.close()

    # ---- channels
    def save_channel(self, cfg: ChannelConfig) -> None:
        now = utcnow()
        with self.conn() as c:
            c.execute(
                """INSERT INTO channels(id,name,config_json,created_at,updated_at) VALUES(?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET name=excluded.name,
                   config_json=excluded.config_json, updated_at=excluded.updated_at""",
                (cfg.id, cfg.name, cfg.model_dump_json(), now, now),
            )

    def get_channel(self, channel_id: str) -> ChannelConfig:
        with self.conn() as c:
            r = c.execute("SELECT config_json FROM channels WHERE id=?", (channel_id,)).fetchone()
        if not r:
            raise KeyError(f"Unknown channel '{channel_id}'")
        return ChannelConfig.model_validate_json(r["config_json"])

    def list_channels(self) -> list[ChannelConfig]:
        with self.conn() as c:
            rows = c.execute("SELECT config_json FROM channels ORDER BY id").fetchall()
        return [ChannelConfig.model_validate_json(r["config_json"]) for r in rows]

    def delete_channel(self, channel_id: str) -> None:
        with self.conn() as c:
            c.execute("DELETE FROM channels WHERE id=?", (channel_id,))

    # ---- videos
    def add_video(self, channel_id: str, topic: str, *, status: str = QUEUED,
                  source: str = "generated", note: str | None = None) -> int:
        now = utcnow()
        with self.conn() as c:
            cur = c.execute(
                """INSERT INTO videos(channel_id,topic,topic_norm,status,source,note,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (channel_id, topic, normalize_topic(topic), status, source, note, now, now),
            )
            return int(cur.lastrowid)

    def get_video(self, video_id: int) -> sqlite3.Row:
        with self.conn() as c:
            r = c.execute("SELECT * FROM videos WHERE id=?", (video_id,)).fetchone()
        if not r:
            raise KeyError(f"Unknown video {video_id}")
        return r

    def set_video(self, video_id: int, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = utcnow()
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.conn() as c:
            c.execute(f"UPDATE videos SET {cols} WHERE id=?", (*fields.values(), video_id))

    def list_videos(self, channel_id: str | None = None, status: str | Iterable[str] | None = None
                    ) -> list[sqlite3.Row]:
        q, args = "SELECT * FROM videos WHERE 1=1", []
        if channel_id:
            q += " AND channel_id=?"
            args.append(channel_id)
        if status:
            st = [status] if isinstance(status, str) else list(status)
            q += f" AND status IN ({','.join('?' * len(st))})"
            args += st
        with self.conn() as c:
            return c.execute(q + " ORDER BY id", args).fetchall()

    def counts(self) -> dict[str, int]:
        with self.conn() as c:
            rows = c.execute("SELECT status, COUNT(*) n FROM videos GROUP BY status").fetchall()
        return {r["status"]: r["n"] for r in rows}

    def total_narration_seconds(self) -> float:
        with self.conn() as c:
            r = c.execute("SELECT COALESCE(SUM(duration_s),0) s FROM videos WHERE status=?", (DONE,)).fetchone()
        return float(r["s"])

    def claim_next(self, *, scripts: bool, voices: bool, channel_ids: list[str] | None = None,
                   limit_ids: set[int] | None = None) -> sqlite3.Row | None:
        """Atomically claim one video. Videos with a saved script are voiced first."""
        wanted = []
        if voices:
            wanted.append(SCRIPT_READY)
        if scripts:
            wanted.append(QUEUED)
        if not wanted:
            return None
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                q = f"SELECT * FROM videos WHERE status IN ({','.join('?' * len(wanted))})"
                args: list[Any] = list(wanted)
                if channel_ids:
                    q += f" AND channel_id IN ({','.join('?' * len(channel_ids))})"
                    args += channel_ids
                if limit_ids is not None:
                    q += f" AND id IN ({','.join('?' * len(limit_ids)) or 'NULL'})"
                    args += list(limit_ids)
                q += " ORDER BY (status='script_ready') DESC, id LIMIT 1"
                r = c.execute(q, args).fetchone()
                if r:
                    new = VOICING if r["status"] == SCRIPT_READY else SCRIPTING
                    c.execute("UPDATE videos SET status=?, attempts=attempts+1, updated_at=? WHERE id=?",
                              (new, utcnow(), r["id"]))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        return r

    def reset_interrupted(self) -> int:
        with self.conn() as c:
            a = c.execute("UPDATE videos SET status=? WHERE status=?", (QUEUED, SCRIPTING)).rowcount
            b = c.execute("UPDATE videos SET status=? WHERE status=?", (SCRIPT_READY, VOICING)).rowcount
        return a + b

    def retry_failed(self) -> int:
        n = 0
        with self.conn() as c:
            n += c.execute("UPDATE videos SET status=?, error=NULL WHERE status=? AND failed_stage='voice'",
                           (SCRIPT_READY, FAILED)).rowcount
            n += c.execute("UPDATE videos SET status=?, error=NULL WHERE status=? AND "
                           "(failed_stage IS NULL OR failed_stage!='voice')", (QUEUED, FAILED)).rowcount
        return n

    # ---- segments
    def get_segments(self, video_id: int) -> list[sqlite3.Row]:
        with self.conn() as c:
            return c.execute("SELECT * FROM segments WHERE video_id=? ORDER BY idx", (video_id,)).fetchall()

    def upsert_segment(self, video_id: int, idx: int, **fields: Any) -> None:
        with self.conn() as c:
            c.execute("INSERT OR IGNORE INTO segments(video_id, idx) VALUES(?,?)", (video_id, idx))
            if fields:
                cols = ", ".join(f"{k}=?" for k in fields)
                c.execute(f"UPDATE segments SET {cols} WHERE video_id=? AND idx=?",
                          (*fields.values(), video_id, idx))

    def reset_segment(self, video_id: int, idx: int, text_hash: str, chars: int) -> None:
        with self.conn() as c:
            c.execute("DELETE FROM segments WHERE video_id=? AND idx=?", (video_id, idx))
        self.upsert_segment(video_id, idx, text_hash=text_hash, chars=chars, status="pending")

    def drop_segments_from(self, video_id: int, idx: int) -> None:
        with self.conn() as c:
            c.execute("DELETE FROM segments WHERE video_id=? AND idx>=?", (video_id, idx))

    # ---- logs and control
    def log(self, level: str, message: str, video_id: int | None = None) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO logs(ts,level,video_id,message) VALUES(?,?,?,?)",
                      (utcnow(), level, video_id, message))

    def get_logs(self, video_id: int | None = None, limit: int = 200) -> list[sqlite3.Row]:
        q, args = "SELECT * FROM logs", []
        if video_id is not None:
            q += " WHERE video_id=?"
            args.append(video_id)
        with self.conn() as c:
            rows = c.execute(q + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
        return list(reversed(rows))

    def get_control(self, key: str, default: str = "") -> str:
        with self.conn() as c:
            r = c.execute("SELECT value FROM control WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def set_control(self, key: str, value: str) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO control(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                      (key, value))
