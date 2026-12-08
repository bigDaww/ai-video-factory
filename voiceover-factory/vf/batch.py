from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import db as dbm
from .config import MAX_CONCURRENCY, redact
from .pipeline import BatchAbort, Ctx, ItemFailed, StopRequested, generate_script, voice_video


class RunnerBusy(RuntimeError):
    pass


def deadline_passed(ctx: Ctx) -> bool:
    return ctx.s.enforce_deadline and ctx.s.time_left().total_seconds() <= 0


def _heartbeat(ctx: Ctx, stop: threading.Event) -> None:
    while not stop.is_set():
        ctx.db.set_control("runner_heartbeat", str(time.time()))
        stop.wait(5)


def runner_active(db: dbm.DB) -> bool:
    try:
        return time.time() - float(db.get_control("runner_heartbeat", "0")) < 20
    except ValueError:
        return False


def run_batch(ctx: Ctx, *, concurrency: int = 1, scripts: bool = True, voices: bool = True,
              channel_ids: list[str] | None = None, retry_failed: bool = False,
              limit: int | None = None, video_ids: set[int] | None = None) -> dict:
    db = ctx.db
    if runner_active(db):
        raise RunnerBusy("Another batch is already running (heartbeat seen in the last 20 s).")
    if voices and deadline_passed(ctx):
        raise BatchAbort("The promotional deadline has passed. Audio generation is disabled so no paid "
                         "request can be made. Set VF_ENFORCE_DEADLINE=false only if HeyGen confirms the "
                         "free model is still free.")
    concurrency = max(1, min(concurrency, MAX_CONCURRENCY))
    n = db.reset_interrupted()
    if n:
        ctx.log("INFO", f"Resumed {n} interrupted video(s)")
    if retry_failed:
        ctx.log("INFO", f"Re-queued {db.retry_failed()} failed video(s)")
    db.set_control("stop", "0")
    db.set_control("paused", "0")
    db.set_control("fatal_error", "")
    hb_stop = threading.Event()
    threading.Thread(target=_heartbeat, args=(ctx, hb_stop), daemon=True).start()

    lock = threading.Lock()
    taken = {"n": 0}
    stats = {"done": 0, "failed": 0, "scripts": 0, "held": 0}
    ctx.log("INFO", f"Batch started (concurrency {concurrency}, {ctx.limiter.interval:.1f}s min spacing, "
                    f"scripts={scripts}, voices={voices}); deadline in {ctx.s.time_left()}")

    def process(row) -> None:
        vid = row["id"]
        stage = "script" if row["status"] == dbm.QUEUED else "voice"
        try:
            if stage == "script":
                generate_script(ctx, vid)
                stats["scripts"] += 1
                row2 = db.get_video(vid)
                if row2["status"] != dbm.SCRIPT_READY:
                    stats["held"] += 1
                    return
                if not voices:
                    return
                db.set_video(vid, status=dbm.VOICING)
                stage = "voice"
            voice_video(ctx, vid)
            stats["done"] += 1
        except ItemFailed as e:
            db.set_video(vid, status=dbm.FAILED, failed_stage=stage, error=redact(e))
            ctx.log("ERROR", f"Failed during {stage}: {redact(e)}", vid)
            stats["failed"] += 1
        except (StopRequested, BatchAbort) as e:
            db.set_video(vid, status=dbm.QUEUED if stage == "script" else dbm.SCRIPT_READY)
            if isinstance(e, BatchAbort):
                db.set_control("fatal_error", redact(e))
                db.set_control("stop", "1")
                ctx.log("ERROR", f"Batch stopped: {redact(e)}", vid)
            raise
        except Exception as e:  # noqa: BLE001
            db.set_video(vid, status=dbm.FAILED, failed_stage=stage, error=f"Unexpected: {redact(repr(e))}")
            ctx.log("ERROR", f"Unexpected error: {redact(repr(e))}", vid)
            stats["failed"] += 1

    def worker() -> None:
        while db.get_control("stop") != "1":
            with lock:
                if limit is not None and taken["n"] >= limit:
                    return
                row = db.claim_next(scripts=scripts, voices=voices, channel_ids=channel_ids, limit_ids=video_ids)
                if row is None:
                    return
                taken["n"] += 1
            try:
                process(row)
            except (StopRequested, BatchAbort):
                return

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            for f in [ex.submit(worker) for _ in range(concurrency)]:
                f.result()
    finally:
        hb_stop.set()
        db.set_control("runner_heartbeat", "0")
    fatal = db.get_control("fatal_error")
    stopped = db.get_control("stop") == "1"
    ctx.log("INFO", f"Batch finished: {stats}" + (f"; STOPPED: {fatal}" if fatal else "; stopped by user" if stopped else ""))
    return {**stats, "fatal_error": fatal or None, "stopped": stopped,
            "total_narration_seconds": db.total_narration_seconds(), "pid": os.getpid()}
