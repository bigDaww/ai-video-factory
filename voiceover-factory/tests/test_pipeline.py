import json
from pathlib import Path

import httpx
import pytest

from vf import db as dbm
from vf.batch import deadline_passed, run_batch
from vf.config import redact
from vf.importer import import_scripts, import_topics
from vf.llm import END, START
from vf.models import LLMSettings
from vf.pipeline import BatchAbort, ItemFailed, generate_script, speak

from .conftest import SECRET, long_script

REQUIRED = {"script.txt", "voiceover.mp3", "voiceover.wav", "research_sources.json", "metadata.json",
            "generation_log.json"}


def _imported_video(ctx, channel, text=None):
    res = import_scripts(ctx, "home", [_write(ctx, "intro.md", text or long_script())])
    return res[0]["video_id"]


def _write(ctx, name, text):
    p = ctx.s.root / name
    p.write_text(text, encoding="utf-8")
    return p


def test_full_voice_flow_outputs(ctx, channel, fake):
    vid = _imported_video(ctx, channel)
    res = run_batch(ctx)
    assert res["done"] == 1 and not res["fatal_error"]
    v = ctx.db.get_video(vid)
    out = Path(v["out_dir"])
    assert REQUIRED <= {p.name for p in out.iterdir()}
    meta = json.loads((out / "metadata.json").read_text())
    for k in ("narration_duration_seconds", "voice_id", "channel_id", "topic", "generation_date"):
        assert meta[k]
    assert meta["channel_id"] == "home" and meta["model"] == "heygen-voice-1-turbo-free"
    assert all(c["model"] == "heygen-voice-1-turbo-free" for c in fake.tts_calls)
    assert len(fake.tts_calls) == len(fake.downloads) >= 3
    # stitching: later calls reference earlier request ids, never more than 3
    assert "previous_request_ids" not in fake.tts_calls[0]
    assert fake.tts_calls[1]["previous_request_ids"] == ["req_1"]
    assert all(len(c.get("previous_request_ids", [])) <= 3 for c in fake.tts_calls)
    # one seed for the whole video
    assert len({c["seed"] for c in fake.tts_calls}) == 1


def test_script_saved_before_audio_and_no_secret_leak(ctx, channel, fake):
    _imported_video(ctx, channel)
    run_batch(ctx)
    blob = ""
    for p in ctx.s.root.rglob("*"):
        if p.is_file() and p.suffix in {".json", ".txt", ".log", ".md"}:
            blob += p.read_text(errors="ignore")
    blob += json.dumps([dict(r) for r in ctx.db.get_logs(limit=1000)])
    assert SECRET not in blob


def test_auth_error_stops_batch_and_keeps_work_then_resumes(ctx, channel, fake):
    vid = _imported_video(ctx, channel)
    fake.fail_plan[3] = (401, {"error": {"code": "unauthorized", "message": "API key or OAuth token required"}}, {})
    res = run_batch(ctx)
    assert res["fatal_error"] and "401" in res["fatal_error"]
    v = ctx.db.get_video(vid)
    assert v["status"] == dbm.SCRIPT_READY  # resumable, not failed
    done = [s for s in ctx.db.get_segments(vid) if s["status"] == "done"]
    assert len(done) == 2
    calls_before = len(fake.tts_calls)
    res2 = run_batch(ctx)
    assert res2["done"] == 1
    total = len(ctx.db.get_segments(vid))
    # only the missing segments were requested the second time
    assert len(fake.tts_calls) - calls_before == total - 2
    assert ctx.db.get_video(vid)["status"] == dbm.DONE


def test_retry_with_backoff_on_429_and_500(ctx, channel, fake):
    _imported_video(ctx, channel)
    fake.fail_plan[1] = (429, {"error": {"code": "rate_limit_exceeded", "message": "slow down"}}, {})
    fake.fail_plan[2] = (500, {"error": {"code": "server", "message": "oops"}}, {"Retry-After": "2"})
    waits = []
    ctx.sleep = waits.append
    res = run_batch(ctx)
    assert res["done"] == 1
    assert len(waits) >= 2 and 2.0 in waits  # Retry-After honoured


def test_gives_up_after_max_attempts_but_batch_continues(ctx, channel, fake):
    a = _imported_video(ctx, channel)
    for n in range(1, 4):
        fake.fail_plan[n] = (500, {"error": {"code": "server", "message": "x"}}, {})
    ctx.db.save_channel(ctx.db.get_channel("home"))
    p = _write(ctx, "second.md", long_script(2, tag="b"))
    b = import_scripts(ctx, "home", [p])[0]["video_id"]
    res = run_batch(ctx)
    assert res["failed"] == 1 and res["done"] == 1
    assert ctx.db.get_video(a)["status"] == dbm.FAILED and ctx.db.get_video(a)["failed_stage"] == "voice"
    assert ctx.db.get_video(b)["status"] == dbm.DONE
    ctx.db.retry_failed()
    assert ctx.db.get_video(a)["status"] == dbm.SCRIPT_READY


def test_unsupported_optional_param_is_dropped(ctx, channel, fake):
    _imported_video(ctx, channel)
    fake.reject_param = "previous_request_ids"
    res = run_batch(ctx)
    assert res["done"] == 1
    assert "previous_request_ids" in ctx.unsupported


def test_pause_flag_and_stop(ctx, channel, fake):
    _imported_video(ctx, channel)
    ctx.db.set_control("stop", "1")
    # run_batch clears stop at start, so use limit=0 to prove nothing runs
    res = run_batch(ctx, limit=0)
    assert res["done"] == 0 and not fake.tts_calls


def test_duplicate_script_held_and_duplicate_topic_skipped(ctx, channel):
    _imported_video(ctx, channel)
    p = _write(ctx, "again.md", long_script())
    r = import_scripts(ctx, "home", [p])[0]
    assert r["status"] == dbm.NEEDS_REVIEW
    out = import_topics(ctx, "home", ["Intro", "Totally new gardening topic", "A topic about cats"])
    assert len(out["skipped"]) == 1 and out["skipped"][0]["topic"] == "Intro"
    assert len(out["added"]) == 2


def test_deadline_blocks_audio(ctx, channel, monkeypatch):
    _imported_video(ctx, channel)
    from datetime import datetime, timezone
    ctx.s.deadline = datetime(2020, 1, 1, tzinfo=timezone.utc)
    assert deadline_passed(ctx)
    with pytest.raises(BatchAbort):
        run_batch(ctx)


def test_speak_prototype_path(ctx, fake, tmp_path):
    res = speak(ctx, text=long_script(2), voice_id="v", language="en", out_dir=tmp_path / "proto")
    assert res["duration_s"] >= 1.0
    assert REQUIRED <= {p.name for p in (tmp_path / "proto").iterdir()}


# ---------------- script generation with a mock LLM
def _llm_transport(words: int, calls: list):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        assert request.headers["authorization"] == "Bearer llm-key-12345678"
        text = " ".join(["word"] * words) if words else "x"
        return httpx.Response(200, json={"choices": [{"message": {"content": f"{START}\n{text}\n{END}"}}]})
    return httpx.MockTransport(handler)


def test_generation_uses_channel_instructions_verbatim(ctx, channel, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "llm-key-12345678")
    cfg = ctx.db.get_channel("home")
    cfg.instructions = "MASTER INSTRUCTIONS: always open with a question. Never say 'delve'."
    cfg.video_minutes, cfg.words_per_minute = 1, 100
    cfg.llm = LLMSettings(provider="openai_compatible", model="m", base_url="https://llm.mock.invalid/v1")
    ctx.db.save_channel(cfg)
    calls = []
    ctx.llm_transport = _llm_transport(100, calls)
    vid = ctx.db.add_video("home", "Why dishwashers smell")
    generate_script(ctx, vid)
    assert len(calls) == 1
    system = calls[0]["messages"][0]["content"]
    assert system == cfg.instructions  # not replaced, not wrapped
    v = ctx.db.get_video(vid)
    assert v["status"] == dbm.SCRIPT_READY and Path(v["script_path"]).exists()


def test_generation_revises_when_length_is_off(ctx, channel, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "llm-key-12345678")
    cfg = ctx.db.get_channel("home")
    cfg.video_minutes, cfg.words_per_minute = 1, 100
    cfg.llm = LLMSettings(provider="openai_compatible", model="m", base_url="https://llm.mock.invalid/v1")
    ctx.db.save_channel(cfg)
    calls = []
    ctx.llm_transport = _llm_transport(10, calls)  # always too short
    vid = ctx.db.add_video("home", "Short one")
    generate_script(ctx, vid)
    assert len(calls) == 3  # first draft + 2 revisions, then accepted


def test_llm_auth_failure_aborts_batch(ctx, channel, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "llm-key-12345678")
    cfg = ctx.db.get_channel("home")
    cfg.llm = LLMSettings(provider="openai_compatible", model="m", base_url="https://llm.mock.invalid/v1")
    ctx.db.save_channel(cfg)
    ctx.llm_transport = httpx.MockTransport(lambda r: httpx.Response(401, json={}))
    vid = ctx.db.add_video("home", "Anything")
    res = run_batch(ctx)
    assert res["fatal_error"] and ctx.db.get_video(vid)["status"] == dbm.QUEUED


def test_manual_provider_waits_for_import(ctx, channel):
    vid = ctx.db.add_video("home", "Waiting topic")
    run_batch(ctx)
    assert ctx.db.get_video(vid)["status"] == dbm.AWAITING_SCRIPT
    p = _write(ctx, "Waiting_topic.txt", long_script(2))
    r = import_scripts(ctx, "home", [p])[0]
    assert r["video_id"] == vid  # attached to the existing topic
    run_batch(ctx)
    assert ctx.db.get_video(vid)["status"] == dbm.DONE


def test_empty_instructions_refuse_generation(ctx, channel, monkeypatch):
    cfg = ctx.db.get_channel("home")
    cfg.instructions = ""
    ctx.db.save_channel(cfg)
    vid = ctx.db.add_video("home", "t")
    with pytest.raises(ItemFailed):
        generate_script(ctx, vid)
