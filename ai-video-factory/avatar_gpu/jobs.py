"""Persistent record of submitted remote jobs, so an interrupted local session can reconnect.

One JSON file per Modal FunctionCall in data/jobs/<call_id>.json. The budget ledger is the source of truth
for whether a job still needs attention: a job is *active* while its ledger entry is still "reserved"
(submitted, not yet finished/settled). Modal keeps `.spawn()` results for 7 days after completion, so a
reconnect within that window can still collect the video.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

from .budget import BudgetLedger

TERMINAL = {"succeeded", "failed", "cancelled", "expired"}


class JobStore:
    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir) / "jobs"
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, job_id: str) -> Path:
        return self.dir / f"{job_id}.json"

    def load(self, job_id: str) -> dict:
        return json.loads(self.path(job_id).read_text())

    def save(self, rec: dict) -> None:
        p = self.path(rec["job_id"])
        tmp = p.with_name(p.name + f".{os.getpid()}.part")
        tmp.write_text(json.dumps(rec, indent=2))
        os.replace(tmp, p)

    def update(self, job_id: str, **fields) -> dict:
        rec = self.load(job_id)
        rec.update(fields)
        self.save(rec)
        return rec

    def all(self) -> list[dict]:
        out = []
        for p in self.dir.glob("*.json"):
            try:
                out.append(json.loads(p.read_text()))
            except Exception:  # noqa: BLE001
                continue
        return sorted(out, key=lambda r: r.get("submitted_at", 0))

    def active(self, ledger: BudgetLedger, model_key: str | None = None) -> list[dict]:
        """Jobs whose budget reservation is still open, i.e. possibly running or never collected."""
        out = []
        for r in self.all():
            if model_key and r.get("model") != model_key:
                continue
            if r.get("state") in TERMINAL:
                continue
            e = ledger.entry(r.get("ledger_id", ""))
            if e is not None and e["status"] == "reserved":
                out.append(r)
        return out

    def orphan_reservations(self, ledger: BudgetLedger, group: str) -> list[dict]:
        """GPU reservations with no job record: something was (maybe) sent but cannot be tracked."""
        known = {r.get("ledger_id") for r in self.all()}
        return [e for e in ledger.summary()["entries"]
                if e["group"] == group and e["status"] == "reserved" and not e["label"].startswith("weights:")
                and e["id"] not in known]


def progress_logger(data_dir: Path) -> logging.Logger:
    """Logger that writes every line to data/logs/monitor.log immediately (and to the console)."""
    log = logging.getLogger("avatar_gpu.monitor")
    path = Path(data_dir) / "logs" / "monitor.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not any(getattr(h, "_avatar_path", None) == str(path) for h in log.handlers):
        for h in list(log.handlers):
            log.removeHandler(h)
        fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(path, encoding="utf-8")  # FileHandler flushes after every record
        fh.setFormatter(fmt)
        fh._avatar_path = str(path)  # type: ignore[attr-defined]
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(fh)
        log.addHandler(sh)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log


def now() -> float:
    return time.time()
