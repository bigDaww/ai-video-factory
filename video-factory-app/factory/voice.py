"""Voiceover stage and duration analysis.

heygen   : vf.pipeline.voice_segments (free HeyGen model only, segment resume through a private vf database)
existing : the project's inputs/voiceover.(wav|mp3|m4a|flac|ogg|aac), used as one segment
mock     : synthetic tone bursts per word at the channel's speaking rate (test fixture)
"""
from __future__ import annotations

import array
import math
import shutil
import wave
from pathlib import Path

from . import config
from .media import ffmpeg, media_duration, merge_segments
from .util import FatalError, NeedsInput, atomic_write_json, atomic_write_text
from vf.textprep import clean_for_tts, split_text, word_count

AUDIO_EXT = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac")


def narration_text(sections: list[dict], strip_bracketed: bool = True) -> str:
    """Exactly the text that is spoken: section narrations, cleaned, joined by blank lines."""
    return "\n\n".join(t for t in (clean_for_tts(s["narration"], strip_bracketed) for s in sections) if t)


def _synth_words(text: str, wpm: int, path: Path) -> None:
    sr, period = 16000, 64  # 250 Hz tone: exactly 64 samples per cycle
    cycle = array.array("h", [int(5000 * math.sin(2 * math.pi * k / period)) for k in range(period)]).tobytes()
    words = text.split()
    pauses = [0.34 if w[-1] in ".!?" else 0.14 if w[-1] in ",;:" else 0.05 for w in words]
    speak = max(0.2, len(words) * 60.0 / wpm - sum(pauses))
    unit = speak / sum(len(w) + 2 for w in words)
    buf = bytearray()
    for w, p in zip(words, pauses):
        n = max(1, int((len(w) + 2) * unit * sr))
        buf += (cycle * (n // period + 1))[: n * 2]
        buf += b"\x00\x00" * int(p * sr)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wv:
        wv.setnchannels(1)
        wv.setsampwidth(2)
        wv.setframerate(sr)
        wv.writeframes(bytes(buf))


def _heygen(job, text: str, audio: Path) -> tuple[dict, float, int, int]:
    from vf.config import Settings as VfSettings
    from vf.db import DB as VfDB
    from vf.pipeline import BatchAbort, Ctx, ItemFailed, StopRequested, voice_segments

    vs = VfSettings.load(root=config.VF_ROOT, data_dir=job.settings.vf_data_dir)
    if vs.enforce_deadline and vs.time_left().total_seconds() <= 0:
        raise FatalError("The HeyGen free voice offer deadline has passed (vf refuses paid models). "
                         "Set providers.tts to 'existing' (supply inputs/voiceover.*) or 'mock'.")
    if not vs.heygen_api_key:
        raise FatalError("HEYGEN_API_KEY is not set (voiceover-factory/.env or video-factory-app/.env)")
    vdb = VfDB(vs.db_path)
    ch = job.profile.script.model_copy(update={"voice_id": job.profile.voice_id})
    vdb.save_channel(ch)
    vid = job.project.get("vf_video_id")
    if not vid:
        vid = vdb.add_video(ch.id, job.project["topic"], status="voicing", source="imported",
                            note=f"factory project {job.project['id']}")
        job.store.set_project(job.project["id"], vf_video_id=vid)
        job.project["vf_video_id"] = vid
    try:
        res = voice_segments(Ctx(vs, vdb, echo=False), video_id=vid, channel=ch, script_text=text,
                             work_dir=audio / "segments", out_dir=audio)
    except BatchAbort as e:
        raise FatalError(f"HeyGen: {e}") from None
    except (ItemFailed, StopRequested) as e:
        raise RuntimeError(f"HeyGen narration failed: {e}") from None
    vdb.set_video(vid, status="done", duration_s=res["duration_s"])
    new_chars = sum(s["chars"] for s in res["segments"] if not s.get("resumed"))
    job.cost("tts", "heygen", usd=0.0, units=new_chars, unit="characters", free=True, estimated=False,
             note=f"free model; {sum(1 for s in res['segments'] if s.get('resumed'))} segment(s) resumed")
    return res, vs.gap_ms / 1000.0, vs.fade_ms, res["max_chars"]


def run(job) -> dict:
    prof, d = job.profile, job.dir
    sections = job.read("script/sections.json")["sections"]
    text = narration_text(sections, prof.script.strip_bracketed)
    audio = d / "audio"
    if audio.exists():
        for f in audio.glob("voiceover.*"):
            f.unlink()
    atomic_write_text(audio / "narration.txt", text)
    existing = next((d / "inputs" / f"voiceover{e}" for e in AUDIO_EXT if (d / "inputs" / f"voiceover{e}").is_file()), None)
    kind = "existing" if existing else prof.providers.tts
    fixture = kind == "mock"
    if kind == "heygen":
        res, gap, fade, max_chars = _heygen(job, text, audio)
        chunks = split_text(clean_for_tts(text, prof.script.strip_bracketed), max_chars)
        durations = [s["duration_s"] for s in res["segments"]]
    elif kind == "existing":
        src = existing
        if not src:
            raise NeedsInput(f"providers.tts is 'existing': put your narration at {d / 'inputs'}/voiceover.wav (or .mp3)")
        seg = audio / "segments" / "seg_000.wav"
        seg.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg(["-i", str(src), "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", str(seg)])
        gap, fade, max_chars, chunks = 0.0, 15, len(text) + 1, [text]
        merge_segments([seg], audio / "voiceover.wav", audio / "voiceover.mp3", fade_ms=fade, gap_ms=0)
        durations = [media_duration(seg)]
        job.cost("tts", "existing", usd=0.0, free=True, estimated=False, note=src.name)
    else:  # mock
        max_chars = prof.script.max_chars or 9000
        chunks = split_text(text, max_chars)
        segs = []
        shutil.rmtree(audio / "segments", ignore_errors=True)
        for i, c in enumerate(chunks):
            segs.append(audio / "segments" / f"seg_{i:03d}.wav")
            _synth_words(c, prof.script.words_per_minute, segs[-1])
        gap, fade = 0.15, 15
        merge_segments(segs, audio / "voiceover.wav", audio / "voiceover.mp3", fade_ms=fade, gap_ms=int(gap * 1000))
        durations = [media_duration(s) for s in segs]
        job.cost("tts", "mock", usd=0.0, free=True, fixture=True, estimated=False, units=len(text), unit="characters")

    total = media_duration(audio / "voiceover.wav")
    segments, t = [], 0.0
    for i, dur in enumerate(durations):
        segments.append({"idx": i, "chars": len(chunks[i]) if i < len(chunks) else 0, "start": round(t, 4),
                         "end": round(t + dur, 4), "duration_s": round(dur, 4), "file": f"audio/segments/seg_{i:03d}.wav"})
        t += dur + gap
    expected = t - gap
    if abs(expected - total) > 0.15:
        job.log(f"Segment timeline {expected:.2f}s differs from voiceover.wav {total:.2f}s; scaling", level="WARN")
        k = total / expected if expected else 1.0
        for s in segments:
            s["start"], s["end"] = round(s["start"] * k, 4), round(s["end"] * k, 4)
    words = word_count(text)
    target_s = prof.script.video_minutes * 60
    out = {"provider": kind, "fixture": fixture, "duration_s": round(total, 3), "gap_s": gap, "fade_ms": fade,
           "max_chars": max_chars, "chunks": chunks, "segments": segments, "characters": len(text), "words": words,
           "wpm_actual": round(words / (total / 60), 1) if total else None, "target_s": target_s,
           "duration_vs_target": round(total / target_s, 3) if target_s else None}
    atomic_write_json(audio / "voice.json", out)
    if len(chunks) != len(segments):
        raise RuntimeError(f"{len(chunks)} text chunks but {len(segments)} audio segments; cannot align")
    return {k: out[k] for k in ("provider", "duration_s", "words", "wpm_actual", "duration_vs_target")} | {
        "segments": len(segments), "fixture": fixture}
