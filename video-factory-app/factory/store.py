"""SQLite state: projects (also the batch queue), stage status and input hashes, costs, progress events."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .util import slugify, utcnow

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects(
  id TEXT PRIMARY KEY, channel_id TEXT NOT NULL, topic TEXT NOT NULL, status TEXT NOT NULL,
  stage TEXT, error TEXT, dir TEXT NOT NULL, vf_video_id INTEGER,
  created_at TEXT, updated_at TEXT, finished_at TEXT);
CREATE INDEX IF NOT EXISTS ix_projects_status ON projects(status);
CREATE TABLE IF NOT EXISTS stages(
  project_id TEXT NOT NULL, stage TEXT NOT NULL, status TEXT NOT NULL, input_hash TEXT,
  started_at TEXT, finished_at TEXT, elapsed_s REAL, attempts INTEGER DEFAULT 0, error TEXT, summary TEXT,
  PRIMARY KEY(project_id, stage));
CREATE TABLE IF NOT EXISTS costs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, project_id TEXT, stage TEXT, provider TEXT, category TEXT,
  units REAL, unit TEXT, usd REAL, estimated INTEGER, free INTEGER, fixture INTEGER, cache_hit INTEGER, note TEXT);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, project_id TEXT, stage TEXT, level TEXT, message TEXT);
"""

# Project status values
QUEUED, RUNNING, DONE, FAILED, NEEDS_INPUT = "queued", "running", "done", "failed", "needs_input"


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        try:
            yield c
        finally:
            c.close()

    # ------------------------------------------------------------------ projects
    def add_project(self, channel_id: str, topic: str, projects_dir: Path) -> dict:
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            n = c.execute("SELECT COUNT(*) FROM projects WHERE channel_id=?", (channel_id,)).fetchone()[0] + 1
            pid = f"{channel_id}-{n:04d}-{slugify(topic, 40)}"
            d = Path(projects_dir) / pid
            now = utcnow()
            c.execute("INSERT INTO projects(id, channel_id, topic, status, dir, created_at, updated_at) "
                      "VALUES(?,?,?,?,?,?,?)", (pid, channel_id, topic, QUEUED, str(d), now, now))
            c.execute("COMMIT")
        return self.get_project(pid)

    def get_project(self, pid: str) -> dict:
        with self.conn() as c:
            r = c.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
        if not r:
            raise KeyError(f"No project '{pid}'")
        return dict(r)

    def list_projects(self, channel_id: str | None = None, status: str | None = None) -> list[dict]:
        q, a = "SELECT * FROM projects WHERE 1=1", []
        if channel_id:
            q, a = q + " AND channel_id=?", a + [channel_id]
        if status:
            q, a = q + " AND status=?", a + [status]
        with self.conn() as c:
            return [dict(r) for r in c.execute(q + " ORDER BY created_at, id", a)]

    def set_project(self, pid: str, **fields: Any) -> None:
        fields["updated_at"] = utcnow()
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.conn() as c:
            c.execute(f"UPDATE projects SET {cols} WHERE id=?", (*fields.values(), pid))

    def claim_next(self, channel_ids: list[str] | None = None, project_ids: list[str] | None = None,
                   retry_failed: bool = False, exclude: list[str] | None = None) -> dict | None:
        """Atomically take the next queued (or failed, if retrying) project and mark it running."""
        states = [QUEUED, FAILED] if retry_failed else [QUEUED]
        q = f"SELECT id FROM projects WHERE status IN ({','.join('?' * len(states))})"
        a: list[Any] = list(states)
        if exclude:
            q += f" AND id NOT IN ({','.join('?' * len(exclude))})"
            a += exclude
        if channel_ids:
            q += f" AND channel_id IN ({','.join('?' * len(channel_ids))})"
            a += channel_ids
        if project_ids:
            q += f" AND id IN ({','.join('?' * len(project_ids))})"
            a += project_ids
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            r = c.execute(q + " ORDER BY created_at, id LIMIT 1", a).fetchone()
            if not r:
                c.execute("COMMIT")
                return None
            c.execute("UPDATE projects SET status=?, error=NULL, updated_at=? WHERE id=?", (RUNNING, utcnow(), r["id"]))
            c.execute("COMMIT")
        return self.get_project(r["id"])

    def reset_interrupted(self) -> int:
        """A crash leaves projects 'running'; put them back in the queue (stages resume from their records)."""
        with self.conn() as c:
            return c.execute("UPDATE projects SET status=? WHERE status=?", (QUEUED, RUNNING)).rowcount

    # ------------------------------------------------------------------ stages
    def stage(self, pid: str, stage: str) -> dict | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM stages WHERE project_id=? AND stage=?", (pid, stage)).fetchone()
        return dict(r) if r else None

    def stages(self, pid: str) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM stages WHERE project_id=?", (pid,))]

    def set_stage(self, pid: str, stage: str, **f: Any) -> None:
        if "summary" in f and not isinstance(f["summary"], (str, type(None))):
            f["summary"] = json.dumps(f["summary"], default=str)
        with self.conn() as c:
            c.execute("INSERT OR IGNORE INTO stages(project_id, stage, status) VALUES(?,?,?)", (pid, stage, "pending"))
            if f:
                cols = ", ".join(f"{k}=?" for k in f)
                c.execute(f"UPDATE stages SET {cols} WHERE project_id=? AND stage=?", (*f.values(), pid, stage))

    # ------------------------------------------------------------------ costs
    def add_cost(self, pid: str, stage: str, provider: str, category: str, *, usd: float = 0.0, units: float = 0,
                 unit: str = "", estimated: bool = True, free: bool = False, fixture: bool = False,
                 cache_hit: bool = False, note: str = "") -> None:
        with self.conn() as c:
            c.execute("INSERT INTO costs(ts, project_id, stage, provider, category, units, unit, usd, estimated, free,"
                      " fixture, cache_hit, note) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (utcnow(), pid, stage, provider, category, units, unit, round(usd, 6), int(estimated),
                       int(free), int(fixture), int(cache_hit), note))

    def project_spend(self, pid: str) -> float:
        with self.conn() as c:
            return float(c.execute("SELECT COALESCE(SUM(usd),0) FROM costs WHERE project_id=? AND cache_hit=0",
                                   (pid,)).fetchone()[0])

    def costs(self, pid: str | None = None) -> list[dict]:
        q, a = "SELECT * FROM costs", []
        if pid:
            q, a = q + " WHERE project_id=?", [pid]
        with self.conn() as c:
            return [dict(r) for r in c.execute(q + " ORDER BY id", a)]

    # ------------------------------------------------------------------ events
    def event(self, pid: str | None, stage: str | None, level: str, message: str) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO events(ts, project_id, stage, level, message) VALUES(?,?,?,?,?)",
                      (utcnow(), pid, stage, level, message))

    def events(self, pid: str, limit: int = 50) -> list[dict]:
        with self.conn() as c:
            rows = c.execute("SELECT * FROM events WHERE project_id=? ORDER BY id DESC LIMIT ?", (pid, limit))
            return [dict(r) for r in rows][::-1]
