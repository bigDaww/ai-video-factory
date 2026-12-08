from __future__ import annotations

import hashlib
import sys
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Callable

import httpx

from . import db as dbm
from .audio import media_duration, merge_segments
from .config import FREE_MODEL, Settings, redact
from .dedupe import find_similar_script
from .heygen import HeyGenClient, HeyGenError
from .llm import END, START, LLMError, extract_script, make_llm
from .models import ChannelConfig
from .research import ResearchError, Source, run_research
from .textprep import clean_for_tts, split_text, word_count
from .util import atomic_write_json, atomic_write_text, backoff_delay, slugify, utcnow

OPTIONAL_PARAMS = {"seed", "previous_request_ids", "expressiveness_boost", "speed"}


class StopRequested(Exception):
    """User asked the runner to stop. Work already saved is kept."""


class BatchAbort(Exception):
    """Fatal condition (authentication, expired access, missing key). The whole batch stops."""


class ItemFailed(Exception):
    """This video failed. The batch continues with the next one."""


class RateLimiter:
    def __init__(self, rpm: int):
        self.interval = 60.0 / max(1, rpm)
        self._next = 0.0
        self._lock = threading.Lock()

    def acquire(self, sleep: Callable[[float], None] = time.sleep) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self.interval
        if slot > now:
            sleep(slot - now)

    def cooldown(self, seconds: float) -> None:
        with self._lock:
            self._next = max(self._next, time.monotonic() + seconds)


class Ctx:
    def __init__(self, settings: Settings, db: dbm.DB, *, transport: httpx.BaseTransport | None = None,
                 rpm: int | None = None, sleep: Callable[[float], None] = time.sleep, echo: bool = True):
        self.s, self.db, self.transport, self.sleep, self.echo = settings, db, transport, sleep, echo
        self.llm_transport: httpx.BaseTransport | None = None  # tests only
        self.search_transport: httpx.BaseTransport | None = None  # tests only
        self.limiter = RateLimiter(min(rpm or settings.rpm, 30))
        self.unsupported: set[str] = set()
        self._client: HeyGenClient | None = None
        self._lock = threading.Lock()
        settings.log_dir.mkdir(parents=True, exist_ok=True)

    def log(self, level: str, msg: str, video_id: int | None = None) -> None:
        msg = redact(msg)
        self.db.log(level, msg, video_id)
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {level:<5} {('v' + str(video_id)) if video_id else '-':<5} {msg}"
        with open(self.s.log_dir / "vf.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.echo:
            print(line, file=sys.stderr, flush=True)

    def heygen(self) -> HeyGenClient:
        with self._lock:
            if self._client is None:
                key = self.s.heygen_api_key
                if not key:
                    raise BatchAbort("HEYGEN_API_KEY is not set. Add it to .env.")
                self._client = HeyGenClient(key, self.s.heygen_base_url, transport=self.transport)
            return self._client

    def checkpoint(self) -> None:
        while self.db.get_control("paused") == "1":
            if self.db.get_control("stop") == "1":
                break
            time.sleep(1)
        if self.db.get_control("stop") == "1":
            raise StopRequested()


# --------------------------------------------------------------------------------------------
# Audio generation
# --------------------------------------------------------------------------------------------

def produce_segment(ctx: Ctx, params: dict[str, Any], dest: Path, video_id: int | None):
    """Request one segment and download it immediately. Retries with exponential backoff."""
    client = ctx.heygen()
    attempts = 0
    while True:
        ctx.checkpoint()
        attempts += 1
        send = {k: v for k, v in params.items() if k not in ctx.unsupported and v is not None}
        ctx.limiter.acquire(ctx.sleep)
        try:
            res = client.synthesize(**send)
            client.download(res.audio_url, dest)
            return res, attempts
        except HeyGenError as e:
            if e.kind == "fatal":
                raise BatchAbort(redact(e)) from None
            if e.kind == "permanent":
                if e.param in OPTIONAL_PARAMS and e.param in send:
                    ctx.unsupported.add(e.param)
                    ctx.log("WARN", f"HeyGen rejected optional parameter '{e.param}'; continuing without it", video_id)
                    attempts -= 1
                    continue
                raise ItemFailed(redact(e)) from None
            if attempts >= ctx.s.max_attempts:
                raise ItemFailed(f"Gave up after {attempts} attempts: {redact(e)}") from None
            wait = e.retry_after if e.retry_after is not None else backoff_delay(attempts)
            ctx.limiter.cooldown(wait)
            ctx.log("WARN", f"Attempt {attempts} failed ({redact(e)}). Retrying in {wait:.0f}s", video_id)
            ctx.sleep(wait)


def _seed_for(channel_id: str, video_id: int | None) -> int | None:
    if video_id is None:
        return None
    return zlib.crc32(f"{channel_id}:{video_id}".encode()) & 0xFFFFFFFF


def _seg_hash(chunk: str, voice_id: str, language: str, seed: int | None) -> str:
    h = hashlib.sha256(f"{FREE_MODEL}|{voice_id}|{language}|{seed}|{chunk}".encode()).hexdigest()
    return h[:24]


def voice_segments(ctx: Ctx, *, video_id: int | None, channel: ChannelConfig, script_text: str,
                   work_dir: Path, out_dir: Path) -> dict:
    """Generate (or resume) all segments, merge, and write voiceover.wav / voiceover.mp3."""
    text = clean_for_tts(script_text, channel.strip_bracketed)
    if not text:
        raise ItemFailed("Script is empty after cleaning")
    max_chars = channel.max_chars or ctx.s.max_chars
    chunks = split_text(text, max_chars)
    seed = _seed_for(channel.id, video_id) if channel.consistent_seed else None
    work_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    # Sync the segment table with the current script. Unchanged finished segments are kept.
    existing = {s["idx"]: s for s in ctx.db.get_segments(video_id)} if video_id else {}
    plan = []
    for i, chunk in enumerate(chunks):
        h = _seg_hash(chunk, channel.voice_id, channel.language, seed)
        path = work_dir / f"seg_{i:03d}.wav"
        row = existing.get(i)
        keep = bool(row and row["status"] == "done" and row["text_hash"] == h and Path(row["audio_path"] or "").exists())
        if video_id and not keep:
            ctx.db.reset_segment(video_id, i, h, len(chunk))
        plan.append((i, chunk, h, path, keep))
    if video_id:
        ctx.db.drop_segments_from(video_id, len(chunks))

    seg_info: list[dict] = []
    prev_ids: list[str] = []
    for i, chunk, h, path, keep in plan:
        if keep:
            row = existing[i]
            prev_ids = (prev_ids + [row["request_id"]])[-3:] if row["request_id"] else prev_ids
            seg_info.append({"idx": i, "chars": len(chunk), "status": "done", "resumed": True,
                             "request_id": row["request_id"], "duration_s": row["duration_s"],
                             "attempts": row["attempts"], "elapsed_s": row["elapsed_s"]})
            continue
        ctx.checkpoint()
        t0 = time.monotonic()
        params = dict(text=chunk, voice_id=channel.voice_id, language=channel.language, seed=seed,
                      expressiveness_boost=channel.expressiveness_boost, speed=channel.speed,
                      previous_request_ids=list(prev_ids) or None)
        ctx.log("INFO", f"Segment {i + 1}/{len(chunks)}: requesting {len(chunk)} characters", video_id)
        try:
            res, attempts = produce_segment(ctx, params, path, video_id)
        except ItemFailed as e:
            if video_id:
                ctx.db.upsert_segment(video_id, i, status="failed", error=str(e))
            raise
        actual = media_duration(path)
        if abs(actual - res.duration) > max(1.0, 0.05 * res.duration):
            ctx.log("WARN", f"Segment {i}: file is {actual:.1f}s but API reported {res.duration:.1f}s", video_id)
        elapsed = time.monotonic() - t0
        if res.request_id:
            prev_ids = (prev_ids + [res.request_id])[-3:]
        info = {"idx": i, "chars": len(chunk), "status": "done", "resumed": False, "request_id": res.request_id,
                "duration_s": round(actual, 3), "attempts": attempts, "elapsed_s": round(elapsed, 2),
                "language": res.language}
        seg_info.append(info)
        if video_id:
            ctx.db.upsert_segment(video_id, i, status="done", audio_path=str(path), request_id=res.request_id,
                                  duration_s=actual, attempts=attempts, elapsed_s=elapsed, error=None)
        ctx.log("INFO", f"Segment {i + 1}/{len(chunks)} saved ({actual:.1f}s audio in {elapsed:.1f}s)", video_id)

    ctx.checkpoint()
    wav, mp3 = out_dir / "voiceover.wav", out_dir / "voiceover.mp3"
    duration = merge_segments([p for _, _, _, p, _ in plan], wav, mp3,
                              fade_ms=ctx.s.fade_ms, gap_ms=ctx.s.gap_ms)
    return {"duration_s": round(duration, 3), "segments": seg_info, "characters": sum(len(c) for c in chunks),
            "elapsed_s": round(time.monotonic() - started, 2), "seed": seed, "max_chars": max_chars,
            "unsupported_params_dropped": sorted(ctx.unsupported)}


def speak(ctx: Ctx, *, text: str, voice_id: str, language: str, out_dir: Path, topic: str = "voice test",
          channel_id: str = "adhoc", strip_bracketed: bool = True) -> dict:
    """Standalone prototype path: one text in, one voiceover out. No channel or batch needed."""
    ch = ChannelConfig(id=channel_id, name=channel_id, voice_id=voice_id, language=language,
                       strip_bracketed=strip_bracketed)
    out_dir = Path(out_dir)
    atomic_write_text(out_dir / "script.txt", text)
    atomic_write_json(out_dir / "research_sources.json", {"mode": "none", "sources": []})
    result = voice_segments(ctx, video_id=None, channel=ch, script_text=text,
                            work_dir=out_dir / "segments", out_dir=out_dir)
    _write_final(out_dir, ch, topic, None, "imported", word_count(text), result, {}, [])
    return result


# --------------------------------------------------------------------------------------------
# Script generation
# --------------------------------------------------------------------------------------------

CONTRACT = (
    "Output format (technical requirement for text-to-speech, not a style rule): reply with only the "
    "finished narration as plain spoken text, paragraphs separated by one blank line. No Markdown, no "
    f"headings, no stage directions, no commentary. Put the narration between a line containing {START} "
    f"and a line containing {END}."
)


def build_prompts(ch: ChannelConfig, topic: str, sources: list[Source]) -> tuple[str, str]:
    system = ch.instructions.strip()
    parts = [f"Topic: {topic}"]
    if ch.language:
        parts.append(f"Language code of the narration: {ch.language}")
    if ch.audience:
        parts.append(f"Target audience: {ch.audience}")
    parts.append(f"Target length: about {ch.target_words} spoken words (roughly {ch.video_minutes:g} minutes).")
    if sources:
        block = []
        for n, s in enumerate(sources, 1):
            block.append(f"[{n}] {s.title} ({s.url})\n{s.excerpt[:1500]}")
        parts.append("Research material (use only facts supported here; do not invent statistics or "
                     "quotes):\n\n" + "\n\n".join(block))
    if ch.reference_scripts:
        budget = 12_000 // len(ch.reference_scripts)
        refs = "\n\n".join(f"--- Reference script: {r.name} ---\n{r.text[:budget]}" for r in ch.reference_scripts)
        parts.append("Reference scripts from this channel (match their voice and structure, do not copy "
                     "their wording or facts):\n\n" + refs)
    parts.append(CONTRACT)
    return system, "\n\n".join(parts)


def _llm_call(ctx: Ctx, llm, system: str, user: str, video_id: int) -> str:
    attempts = 0
    while True:
        ctx.checkpoint()
        attempts += 1
        try:
            return llm.generate(system, user)
        except LLMError as e:
            if e.fatal:
                raise BatchAbort(redact(e)) from None
            if not e.retryable or attempts >= ctx.s.max_attempts:
                raise ItemFailed(redact(e)) from None
            wait = backoff_delay(attempts)
            ctx.log("WARN", f"LLM attempt {attempts} failed ({redact(e)}). Retrying in {wait:.0f}s", video_id)
            ctx.sleep(wait)


def video_dir(ctx: Ctx, ch: ChannelConfig, video_id: int, topic: str) -> Path:
    base = Path(ch.output_dir) if ch.output_dir else ctx.s.root / "output" / ch.id
    return base / f"{video_id:04d}-{slugify(topic)}"


def generate_script(ctx: Ctx, video_id: int) -> None:
    v = ctx.db.get_video(video_id)
    ch = ctx.db.get_channel(v["channel_id"])
    out_dir = video_dir(ctx, ch, video_id, v["topic"])
    ctx.db.set_video(video_id, out_dir=str(out_dir))
    if not ch.instructions.strip():
        raise ItemFailed(f"Channel '{ch.id}' has no script instructions. Add them before generating.")
    t0 = time.monotonic()
    if ch.llm.provider == "manual":
        ctx.db.set_video(video_id, status=dbm.AWAITING_SCRIPT, note="Channel uses the manual provider; import a script")
        ctx.log("INFO", "Channel uses manual provider; waiting for an imported script", video_id)
        return
    try:
        sources = run_research(v["topic"], ch.research, ctx.search_transport)
    except ResearchError as e:
        if e.fatal:
            raise BatchAbort(redact(e)) from None
        raise ItemFailed(redact(e)) from None
    ctx.log("INFO", f"Research mode '{ch.research.mode}': {len(sources)} source(s)", video_id)
    atomic_write_json(out_dir / "research_sources.json",
                      {"mode": ch.research.mode, "topic": v["topic"], "retrieved_at": utcnow(),
                       "sources": [s.to_dict() for s in sources]})
    try:
        llm = make_llm(ch.llm, ctx.llm_transport)
    except LLMError as e:
        raise BatchAbort(redact(e)) from None
    system, user = build_prompts(ch, v["topic"], sources)
    ctx.log("INFO", f"Generating script with {llm.name} (target {ch.target_words} words)", video_id)
    script, found = extract_script(_llm_call(ctx, llm, system, user, video_id))
    revisions = 0
    target = ch.target_words
    while revisions < 2 and script and not (0.8 * target <= word_count(script) <= 1.25 * target):
        n = word_count(script)
        direction = "expand it" if n < target else "tighten it"
        ctx.log("INFO", f"Draft has {n} words (target {target}); asking for a revision to {direction}", video_id)
        fix = (f"{user}\n\nHere is your previous draft ({n} words). Revise it to land near {target} words: "
               f"{direction} while keeping the same topic, structure and voice. Return the full revised "
               f"narration.\n\n{START}\n{script}\n{END}")
        script, found = extract_script(_llm_call(ctx, llm, system, fix, video_id))
        revisions += 1
    if not script.strip():
        raise ItemFailed("LLM returned an empty script")
    if not found:
        ctx.log("WARN", f"LLM output had no {START} markers; saved the full reply", video_id)
    atomic_write_text(out_dir / "script.txt", script.strip() + "\n")  # saved BEFORE any audio request
    info = {"llm_provider": llm.name, "llm_model": ch.llm.model, "revisions": revisions,
            "sources": len(sources), "markers_found": found, "script_seconds": round(time.monotonic() - t0, 2)}
    _after_script(ctx, video_id, ch, out_dir, script, info, source="generated")


def _after_script(ctx: Ctx, video_id: int, ch: ChannelConfig, out_dir: Path, script: str, info: dict,
                  source: str) -> None:
    words = word_count(script)
    dup = find_similar_script(ctx.db, ch.id, video_id, script, ctx.s.script_dup_threshold)
    import json as _json
    fields: dict[str, Any] = dict(script_path=str(out_dir / "script.txt"), script_words=words,
                                  script_info=_json.dumps(info), source=source, error=None)
    if dup:
        ctx.db.set_video(video_id, status=dbm.NEEDS_REVIEW,
                         note=f"Script overlaps video {dup[0]} '{dup[1]}' ({dup[2]:.0%} shared 5-word phrases)",
                         **fields)
        ctx.log("WARN", f"Repeated script detected vs video {dup[0]} ({dup[2]:.0%}); held for review", video_id)
        return
    ctx.db.set_video(video_id, status=dbm.SCRIPT_READY, **fields)
    ctx.log("INFO", f"Script saved ({words} words)", video_id)


def attach_script(ctx: Ctx, video_id: int, script: str) -> None:
    """Imported, finished script: bypasses generation. Saved before audio like any other."""
    v = ctx.db.get_video(video_id)
    ch = ctx.db.get_channel(v["channel_id"])
    out_dir = video_dir(ctx, ch, video_id, v["topic"])
    ctx.db.set_video(video_id, out_dir=str(out_dir))
    atomic_write_text(out_dir / "script.txt", script.strip() + "\n")
    atomic_write_json(out_dir / "research_sources.json", {"mode": "imported", "topic": v["topic"], "sources": []})
    _after_script(ctx, video_id, ch, out_dir, script, {"llm_provider": "none", "imported": True}, source="imported")


# --------------------------------------------------------------------------------------------
# Voice stage
# --------------------------------------------------------------------------------------------

def voice_video(ctx: Ctx, video_id: int) -> None:
    v = ctx.db.get_video(video_id)
    ch = ctx.db.get_channel(v["channel_id"])
    if not ch.voice_id:
        raise ItemFailed(f"Channel '{ch.id}' has no voice ID")
    out_dir = Path(v["out_dir"])
    script = Path(v["script_path"]).read_text(encoding="utf-8")
    result = voice_segments(ctx, video_id=video_id, channel=ch, script_text=script,
                            work_dir=out_dir / "segments", out_dir=out_dir)
    import json as _json
    info = _json.loads(v["script_info"] or "{}")
    events = [dict(ts=r["ts"], level=r["level"], message=r["message"]) for r in ctx.db.get_logs(video_id, 500)]
    _write_final(out_dir, ch, v["topic"], video_id, v["source"], v["script_words"] or word_count(script),
                 result, info, events)
    ctx.db.set_video(video_id, status=dbm.DONE, duration_s=result["duration_s"], finished_at=utcnow(),
                     elapsed_s=(v["elapsed_s"] or 0) + result["elapsed_s"], error=None, failed_stage=None)
    ctx.log("INFO", f"Done: {result['duration_s']:.1f}s of narration", video_id)


def _write_final(out_dir: Path, ch: ChannelConfig, topic: str, video_id: int | None, source: str,
                 words: int, result: dict, script_info: dict, events: list[dict]) -> None:
    meta = {
        "video_id": video_id, "channel_id": ch.id, "channel_name": ch.name, "topic": topic,
        "voice_id": ch.voice_id, "model": FREE_MODEL, "language": ch.language,
        "generation_date": utcnow(), "narration_duration_seconds": result["duration_s"],
        "script_words": words, "script_source": source, "segments": len(result["segments"]),
        "characters_sent": result["characters"], "seed": result["seed"],
        "files": ["script.txt", "voiceover.mp3", "voiceover.wav", "research_sources.json",
                  "metadata.json", "generation_log.json"],
    }
    atomic_write_json(out_dir / "metadata.json", meta)
    atomic_write_json(out_dir / "generation_log.json", {
        "script_stage": script_info,
        "voice_stage": {k: result[k] for k in ("elapsed_s", "seed", "max_chars", "unsupported_params_dropped")},
        "segments": result["segments"], "events": events})
