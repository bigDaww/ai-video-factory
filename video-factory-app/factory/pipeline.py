"""Stage runner. Each stage records a hash of its inputs; an unchanged stage is skipped (cache), a changed
input re-runs that stage and everything downstream that depends on its outputs. A failed or interrupted
project resumes from the first stage that is not up to date, so finished paid work is never repeated."""
from __future__ import annotations

import time
import traceback
from pathlib import Path

from . import assets, captions, director, export, graphics, render, script, timing, voice
from .broll import MOTION_TEMPLATE
from .library import fingerprint as library_fingerprint
from .profiles import load_profile
from .store import DONE, FAILED, NEEDS_INPUT, RUNNING, Store
from .util import FatalError, NeedsInput, read_json, sha256_file, sha256_json, utcnow

STAGES = ["script", "voice", "timing", "plan", "assets", "captions", "graphics", "render", "export"]
MODULES = {"script": script, "voice": voice, "timing": timing, "plan": director, "assets": assets,
           "captions": captions, "graphics": graphics, "render": render, "export": export}
STAGE_VERSION = 1
PARTIAL = "partial"  # stopped on purpose with --until-stage


class BudgetExceeded(RuntimeError):
    pass


class Job:
    def __init__(self, settings, store: Store, project: dict, profile, echo: bool = True):
        self.settings, self.store, self.project, self.profile, self.echo = settings, store, project, profile, echo
        self.dir = Path(project["dir"])
        self.stage_name: str | None = None

    def log(self, msg: str, level: str = "INFO") -> None:
        self.store.event(self.project["id"], self.stage_name, level, msg)
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {level:<5} {self.project['id']} {self.stage_name or '-'}: {msg}"
        (self.dir / "logs").mkdir(parents=True, exist_ok=True)
        with open(self.dir / "logs" / "pipeline.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.echo:
            print(line, flush=True)

    def cost(self, category: str, provider: str, **kw) -> None:
        self.store.add_cost(self.project["id"], self.stage_name or "", provider, category, **kw)

    def budget_check(self, usd: float, what: str) -> None:
        if usd <= 0:
            return
        spent, cap = self.store.project_spend(self.project["id"]), self.profile.budget.max_usd_per_video
        if spent + usd > cap + 1e-9:
            raise BudgetExceeded(f"Refused: {what} would cost ${usd:.3f}; ${spent:.3f} of the ${cap:.2f} "
                                 f"per-video budget is already used")

    def read(self, rel: str):
        data = read_json(self.dir / rel)
        if data is None:
            raise RuntimeError(f"Missing {rel}; run the earlier stages first")
        return data


def _fh(job: Job, rel: str) -> str | None:
    p = job.dir / rel
    return sha256_file(p) if p.exists() else None


def stage_inputs(job: Job, stage: str):
    prof, pr, r = job.profile, job.profile.providers, job.profile.render
    if stage == "script":
        return {"topic": job.project["topic"], "script": prof.script.model_dump(mode="json"), "llm": pr.llm,
                "imported": _fh(job, "inputs/script.txt")}
    if stage == "voice":
        sc = prof.script
        return {"sections": _fh(job, "script/sections.json"), "tts": pr.tts, "voice": prof.voice_id,
                "language": sc.language, "max_chars": sc.max_chars, "exp": sc.expressiveness_boost, "speed": sc.speed,
                "wpm": sc.words_per_minute, "strip": sc.strip_bracketed,
                "existing": [_fh(job, f"inputs/voiceover{e}") for e in voice.AUDIO_EXT]}
    if stage == "timing":
        return {"voice": _fh(job, "audio/voice.json"), "wav": _fh(job, "audio/voiceover.wav")}
    if stage == "plan":
        return {"sentences": _fh(job, "timeline/sentences.json"), "mix": prof.mix.model_dump(exclude_none=True),
                "style": prof.style.model_dump(exclude={"captions"}), "planner": pr.planner,
                "host": prof.host.model_dump(), "fps": r.fps, "topic": job.project["topic"]}
    if stage == "assets":
        library = {"video_library": library_fingerprint(prof.video_library)} if prof.video_library else {}
        return {"plan": _fh(job, "timeline/plan.json"), "replacements": assets.replacements_fingerprint(job.dir), **library,
                "image": pr.model_dump(include={"image", "image_model", "image_size", "image_quality", "image_base_url"}),
                "style": prof.style.model_dump(include={"background_color", "primary_color", "accent_color"}),
                "wh": [r.width, r.height], "fps": r.fps, "ken_burns": prof.style.ken_burns,
                "broll_motion_template": MOTION_TEMPLATE}
    if stage == "captions":
        return {"words": _fh(job, "timeline/words.json"), "captions": prof.style.captions.model_dump(),
                "wh": [r.width, r.height]}
    if stage == "graphics":
        m = read_json(job.dir / "timeline" / "manifest.json")
        return {"items": graphics.overlay_items(m) if m else None, "frames": m["stats"]["frames"] if m else None,
                "style": prof.style.model_dump(exclude={"captions"}), "engine": r.graphics_engine,
                "hyperframes_cli": bool(graphics.find_hyperframes()), "whf": [r.width, r.height, r.fps]}
    if stage == "render":
        return {"manifest": _fh(job, "timeline/manifest.json"), "ass": _fh(job, "graphics/captions.ass"),
                "graphics": _fh(job, "graphics/graphics.json"), "wav": _fh(job, "audio/voiceover.wav"),
                "audio": prof.audio.model_dump(), "render": r.model_dump(), "ken_burns": prof.style.ken_burns,
                "broll_motion_template": MOTION_TEMPLATE,
                "captions": prof.style.captions.model_dump(include={"enabled", "burn_in"})}
    if stage == "export":
        f = job.dir / "exports" / f"{job.project['id']}.mp4"
        return {"final": [f.stat().st_size, f.stat().st_mtime_ns] if f.exists() else None,
                "manifest": _fh(job, "timeline/manifest.json"), "qc": _fh(job, "render/qc.json"),
                "avatar_costs": _fh(job, "exports/avatar_costs.json")}
    raise KeyError(stage)


def stage_outputs(stage: str, pid: str) -> list[str]:
    return {"script": ["script/sections.json"], "voice": ["audio/voice.json", "audio/voiceover.wav"],
            "timing": ["timeline/words.json", "timeline/sentences.json"], "plan": ["timeline/plan.json"],
            "assets": ["timeline/manifest.json"], "captions": ["exports/captions.srt", "graphics/captions.ass"],
            "graphics": ["graphics/graphics.json"], "render": [f"exports/{pid}.mp4", "render/qc.json"],
            "export": ["exports/production_report.json"]}[stage]


def run_project(settings, store: Store, pid: str, *, from_stage: str | None = None, until_stage: str | None = None,
                force: bool = False, echo: bool = True) -> dict:
    project = store.get_project(pid)
    try:
        profile = load_profile(settings.channels_dir, project["channel_id"])
        options = read_json(Path(project["dir"]) / "inputs/production.json", {}) or {}
        if "avatar_clip_limit" in options:
            profile.mix.talking_head_max_clips = int(options["avatar_clip_limit"])
        if profile.video_library:
            profile.mix.talking_head_ratio = 0
            profile.mix.hook_talking_head = False
            profile.mix.image_share = 0.60
            profile.mix.ai_video_share = 0.40
            profile.mix.graphic_share = 0
            profile.style.chapter_cards = False
            profile.providers.image = "none"
            profile.render.graphics_engine = "ffmpeg"
    except Exception as e:  # noqa: BLE001
        store.set_project(pid, status=FAILED, error=f"Channel profile: {e}")
        return {"project": pid, "status": FAILED, "error": str(e)}
    job = Job(settings, store, project, profile, echo)
    for sub in ("inputs", "replacements", "logs"):
        (job.dir / sub).mkdir(parents=True, exist_ok=True)
    stages = STAGES[: STAGES.index(until_stage) + 1] if until_stage else STAGES
    forced = set(STAGES) if force else set(STAGES[STAGES.index(from_stage):]) if from_stage else set()
    started = time.monotonic()
    saved_voice = read_json(job.dir / "inputs/saved_voice.json", {}) or {}
    if saved_voice and any(_fh(job, relative) != checksum for relative, checksum in saved_voice.items()):
        error = "Saved narration or script files have changed. Restore the saved files before resuming."
        store.set_project(pid, status=NEEDS_INPUT, error=error)
        return {"project": pid, "status": NEEDS_INPUT, "error": error}
    store.set_project(pid, status=RUNNING, error=None)
    for i, st in enumerate(stages, 1):
        job.stage_name = st
        if saved_voice and st in {"script", "voice"}:
            job.log(f"[{i}/{len(STAGES)}] saved for later, reused")
            continue
        h = sha256_json({"v": STAGE_VERSION, "stage": st, "inputs": stage_inputs(job, st)})
        row = store.stage(pid, st)
        if (row and row["status"] == "done" and row["input_hash"] == h and st not in forced
                and all((job.dir / o).exists() for o in stage_outputs(st, pid))):
            job.log(f"[{i}/{len(STAGES)}] up to date, skipped")
            continue
        store.set_stage(pid, st, status="running", started_at=utcnow(), error=None,
                        attempts=(row["attempts"] if row else 0) + 1)
        store.set_project(pid, stage=st)
        job.log(f"[{i}/{len(STAGES)}] started")
        t0 = time.monotonic()
        try:
            summary = MODULES[st].run(job)
        except NeedsInput as e:
            store.set_stage(pid, st, status=NEEDS_INPUT, error=str(e))
            store.set_project(pid, status=NEEDS_INPUT, error=str(e))
            job.log(str(e), level="WARN")
            return {"project": pid, "status": NEEDS_INPUT, "stage": st, "error": str(e)}
        except FatalError as e:
            store.set_stage(pid, st, status="failed", error=str(e))
            store.set_project(pid, status=FAILED, error=f"{st}: {e}")
            job.log(f"FATAL: {e}", level="ERROR")
            raise
        except Exception as e:  # noqa: BLE001
            with open(job.dir / "logs" / "errors.log", "a", encoding="utf-8") as f:
                f.write(f"--- {utcnow()} {st}\n{traceback.format_exc()}\n")
            store.set_stage(pid, st, status="failed", error=str(e)[:2000])
            store.set_project(pid, status=FAILED, error=f"{st}: {str(e)[:500]}")
            job.log(f"failed: {e}", level="ERROR")
            return {"project": pid, "status": FAILED, "stage": st, "error": str(e)}
        el = time.monotonic() - t0
        store.set_stage(pid, st, status="done", input_hash=h, finished_at=utcnow(), elapsed_s=round(el, 2),
                        summary=summary)
        job.log(f"[{i}/{len(STAGES)}] done in {el:.1f}s {summary}")
    status = DONE if stages[-1] == "export" else PARTIAL
    store.set_project(pid, status=status, stage=stages[-1], finished_at=utcnow() if status == DONE else None)
    return {"project": pid, "status": status, "elapsed_s": round(time.monotonic() - started, 1),
            "video": str(job.dir / "exports" / f"{pid}.mp4") if status == DONE else None}
