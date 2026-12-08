"""Spending guard. Every paid Modal call must reserve its WORST-CASE cost first.

Worst case = (startup_timeout + timeout) x (GPU + CPU + memory rate). Because every function has a hard
timeout and retries=0, a job cannot cost more than its reservation. If the approved cap would be
exceeded, the call is refused before anything is sent to Modal.

Reserved entries stay at worst-case until the job reports measured seconds (or you settle them by hand
after checking the Modal dashboard).
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Group:
    name: str
    cap_usd: float


# Caps are code defaults so nothing runs unbounded. Both are user-approved testing budgets:
# $1.00 for FlashHead Lite (weights download + GPU runs) and $3.00 for FlashHead Pro + InfiniteTalk.
DEFAULT_GROUPS = {"lite": 1.00, "pro_infinitetalk": 3.00, "musetalk": 0.50}  # musetalk: user-approved test budget


class BudgetLedger:
    def __init__(self, path: Path, caps: dict[str, float] | None = None):
        self.path = Path(path)
        self.caps = dict(caps or DEFAULT_GROUPS)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write({"caps": self.caps, "entries": []})
        else:
            d = self._read()
            d.setdefault("caps", {}).update({k: v for k, v in self.caps.items() if k not in d["caps"]})
            self.caps = d["caps"]

    def _read(self) -> dict:
        return json.loads(self.path.read_text())

    def _write(self, d: dict) -> None:
        tmp = self.path.with_name(self.path.name + f".{os.getpid()}.part")
        tmp.write_text(json.dumps(d, indent=2))
        os.replace(tmp, self.path)

    def spent(self, group: str) -> float:
        total = 0.0
        for e in self._read()["entries"]:
            if e["group"] == group and e["status"] != "void":
                total += e["actual_usd"] if e["status"] in ("finished", "settled") else e["reserved_usd"]
        return total

    def entry(self, job_id: str) -> dict | None:
        for e in self._read()["entries"]:
            if e["id"] == job_id:
                return e
        return None

    def remaining(self, group: str) -> float:
        return self.caps[group] - self.spent(group)

    def reserve(self, group: str, label: str, worst_case_usd: float, meta: dict | None = None) -> str:
        if group not in self.caps:
            raise KeyError(f"Unknown budget group '{group}'")
        if worst_case_usd > self.remaining(group) + 1e-9:
            raise BudgetExceeded(
                f"Refused: '{label}' could cost up to ${worst_case_usd:.3f} but only "
                f"${self.remaining(group):.3f} of the ${self.caps[group]:.2f} '{group}' budget remains.")
        d = self._read()
        job_id = f"{int(time.time())}-{uuid.uuid4().hex[:6]}"
        d["entries"].append({"id": job_id, "group": group, "label": label, "status": "reserved",
                             "reserved_usd": round(worst_case_usd, 6), "actual_usd": None,
                             "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "meta": meta or {}})
        self._write(d)
        return job_id

    def finish(self, job_id: str, actual_usd: float, status: str = "finished", meta: dict | None = None) -> None:
        d = self._read()
        for e in d["entries"]:
            if e["id"] == job_id:
                e["status"] = status
                e["actual_usd"] = round(min(actual_usd, e["reserved_usd"]) if status == "finished" else actual_usd, 6)
                e["meta"].update(meta or {})
                self._write(d)
                return
        raise KeyError(job_id)

    def void(self, job_id: str, reason: str) -> None:
        """Use only when nothing was sent to Modal (for example, a local error before submission)."""
        d = self._read()
        for e in d["entries"]:
            if e["id"] == job_id and e["status"] == "reserved":
                e["status"], e["meta"]["void_reason"] = "void", reason
                self._write(d)
                return

    def settle(self, job_id: str, actual_usd: float) -> None:
        self.finish(job_id, actual_usd, status="settled")

    def summary(self) -> dict:
        d = self._read()
        return {g: {"cap": cap, "spent_or_reserved": round(self.spent(g), 4),
                    "remaining": round(cap - self.spent(g), 4)} for g, cap in self.caps.items()} | {
            "entries": d["entries"]}
