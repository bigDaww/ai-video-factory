"""Batch production across projects and channels. One project at a time (rendering uses all CPU cores).
Projects come from the queue in creation order; a crash leaves them 'running', which the next batch resets."""
from __future__ import annotations

from .pipeline import run_project
from .store import Store
from .util import FatalError


def run_batch(settings, store: Store, *, channel_ids: list[str] | None = None, project_ids: list[str] | None = None,
              limit: int | None = None, retry_failed: bool = False, echo: bool = True, **kw) -> dict:
    store.reset_interrupted()
    stats: dict = {"done": 0, "failed": 0, "needs_input": 0, "partial": 0, "fatal_error": None, "projects": []}
    seen: list[str] = []
    while limit is None or len(seen) < limit:
        p = store.claim_next(channel_ids, project_ids, retry_failed, exclude=seen)
        if not p:
            break
        seen.append(p["id"])
        try:
            res = run_project(settings, store, p["id"], echo=echo, **kw)
        except FatalError as e:
            stats["fatal_error"] = str(e)
            stats["failed"] += 1
            stats["projects"].append({"project": p["id"], "status": "failed", "error": str(e)})
            break  # credentials or account problems affect every project; stop the batch
        stats[res["status"]] = stats.get(res["status"], 0) + 1
        stats["projects"].append(res)
    return stats
