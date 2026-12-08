from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import db as dbm
from .audio import FFmpegError, find_ffmpeg
from .batch import RunnerBusy, run_batch
from .config import FREE_MODEL, Settings, redact
from .heygen import HeyGenClient, HeyGenError
from .importer import import_scripts, import_topics, parse_topics
from .models import ChannelConfig, ReferenceScript
from .pipeline import BatchAbort, Ctx, ItemFailed, speak
from .util import fmt_duration


def _ctx(args, echo: bool = True) -> Ctx:
    s = Settings.load()
    return Ctx(s, dbm.DB(s.db_path), rpm=getattr(args, "rpm", None), echo=echo)


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8-sig")


def _deadline_line(s: Settings) -> str:
    left = s.time_left()
    if left.total_seconds() <= 0:
        return f"Promotion deadline {s.deadline.isoformat()} has PASSED"
    return f"Promotion ends {s.deadline.isoformat()} (in {fmt_duration(left.total_seconds())})"


# ---------------------------------------------------------------- commands
def cmd_check(args) -> int:
    ctx = _ctx(args, echo=False)
    s = ctx.s
    print(_deadline_line(s))
    print(f"Model locked to: {FREE_MODEL} (paid models are blocked in code)")
    print(f"HEYGEN_API_KEY: {'set' if s.heygen_api_key else 'MISSING (add to .env)'}")
    try:
        ff = find_ffmpeg()
        v = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]
        print(f"FFmpeg: {v}")
    except FFmpegError as e:
        print(f"FFmpeg: MISSING. {e}")
    if s.heygen_api_key:
        try:
            me = HeyGenClient(s.heygen_api_key, s.heygen_base_url).check_auth()
            print(f"HeyGen auth: OK ({', '.join(sorted(me.keys())[:6]) or 'no profile fields'} returned)")
        except HeyGenError as e:
            print(f"HeyGen auth: FAILED. {redact(e)}")
            return 1
    return 0


def cmd_voices(args) -> int:
    s = Settings.load()
    if not s.heygen_api_key:
        print("HEYGEN_API_KEY is not set")
        return 1
    c = HeyGenClient(s.heygen_api_key, s.heygen_base_url)
    try:
        res = c.list_voices(public=True, language=args.language, gender=args.gender, query=args.query,
                            limit=args.limit)
    except HeyGenError as e:
        print(redact(e))
        return 1
    for v in res.get("data", []):
        print(f"{v.get('voice_id')}  {v.get('name', ''):<18} {v.get('gender') or '-':<7} "
              f"{v.get('language') or '-':<4} {v.get('status')}  {', '.join(v.get('tags') or [])}")
    if res.get("has_more"):
        print("(more voices available; narrow with --language / --gender / --query)")
    return 0


def cmd_speak(args) -> int:
    """Prototype: generate one real voiceover from a text file or string. No channel needed."""
    ctx = _ctx(args)
    text = _read(args.text_file) if args.text_file else args.text
    if not text or not text.strip():
        print("Provide --text-file or --text")
        return 2
    if ctx.s.enforce_deadline and ctx.s.time_left().total_seconds() <= 0:
        print("Promotion deadline has passed; refusing to call the API.")
        return 1
    out = Path(args.out or ctx.s.data_dir / "prototype" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    try:
        res = speak(ctx, text=text, voice_id=args.voice, language=args.language, out_dir=out)
    except (BatchAbort, ItemFailed) as e:
        print(f"FAILED: {redact(e)}")
        return 1
    print(f"OK: {res['duration_s']:.1f}s of audio, {len(res['segments'])} segment(s)\n  {out}")
    return 0


def _channel_from_args(args, base: ChannelConfig | None) -> ChannelConfig:
    d = base.model_dump() if base else {"id": args.id, "name": args.name or args.id}
    if args.name:
        d["name"] = args.name
    if args.instructions_file:
        d["instructions"] = _read(args.instructions_file)
    if args.reference:
        d["reference_scripts"] = [ReferenceScript(name=Path(p).name, text=_read(p)).model_dump() for p in args.reference]
    for key, field in [("audience", "audience"), ("language", "language"), ("minutes", "video_minutes"),
                       ("wpm", "words_per_minute"), ("voice", "voice_id"), ("output_dir", "output_dir")]:
        v = getattr(args, key)
        if v is not None:
            d[field] = v
    llm, res = d.setdefault("llm", {}), d.setdefault("research", {})
    for key, field in [("llm_provider", "provider"), ("llm_model", "model"), ("llm_base_url", "base_url"),
                       ("llm_key_env", "api_key_env")]:
        v = getattr(args, key)
        if v is not None:
            llm[field] = v
    if args.research_mode:
        res["mode"] = args.research_mode
    if args.research_notes_file:
        res["notes"] = _read(args.research_notes_file)
    return ChannelConfig.model_validate(d)


def cmd_channel(args) -> int:
    ctx = _ctx(args, echo=False)
    db = ctx.db
    if args.action == "list":
        for c in db.list_channels():
            n = len(db.list_videos(c.id))
            print(f"{c.id:<16} {c.name:<28} voice={c.voice_id or '-':<34} llm={c.llm.provider:<18} videos={n}")
        return 0
    if args.action == "show":
        print(db.get_channel(args.id).model_dump_json(indent=2))
        return 0
    if args.action == "delete":
        db.delete_channel(args.id)
        return 0
    if args.action == "import-json":
        cfg = ChannelConfig.model_validate_json(_read(args.file))
    else:
        try:
            base = db.get_channel(args.id)
        except KeyError:
            base = None
        cfg = _channel_from_args(args, base)
    db.save_channel(cfg)
    print(f"Saved channel '{cfg.id}'")
    return 0


def cmd_topics(args) -> int:
    ctx = _ctx(args)
    res = import_topics(ctx, args.channel, parse_topics(_read(args.file)), force=args.force,
                        all_channels=args.all_channels)
    print(f"Added {len(res['added'])}, skipped {len(res['skipped'])} duplicate(s)")
    for sk in res["skipped"]:
        print(f"  duplicate: {sk['topic']}  (of video {sk['duplicate_of']}, {sk['similarity']:.0%})")
    return 0


def cmd_scripts(args) -> int:
    ctx = _ctx(args)
    paths: list[Path] = []
    for p in args.paths:
        pp = Path(p)
        paths += sorted(x for x in pp.iterdir() if x.suffix.lower() in (".txt", ".md")) if pp.is_dir() else [pp]
    for r in import_scripts(ctx, args.channel, paths):
        print(r)
    return 0


def cmd_run(args) -> int:
    ctx = _ctx(args)
    print(_deadline_line(ctx.s))
    try:
        res = run_batch(ctx, concurrency=args.concurrency, scripts=not args.voice_only, voices=not args.script_only,
                        channel_ids=args.channel or None, retry_failed=args.retry_failed, limit=args.limit)
    except RunnerBusy as e:
        print(e)
        return 1
    except BatchAbort as e:
        print(f"STOPPED: {redact(e)}")
        return 1
    print(json.dumps(res, indent=2))
    return 1 if res["fatal_error"] else 0


def cmd_control(args) -> int:
    db = dbm.DB(Settings.load().db_path)
    if args.cmd == "pause":
        db.set_control("paused", "1")
    elif args.cmd == "resume":
        db.set_control("paused", "0")
    elif args.cmd == "stop":
        db.set_control("stop", "1")
    print(f"{args.cmd}: ok")
    return 0


def cmd_approve(args) -> int:
    db = dbm.DB(Settings.load().db_path)
    v = db.get_video(args.video_id)
    if v["status"] != dbm.NEEDS_REVIEW:
        print(f"Video {args.video_id} is '{v['status']}', not needs_review")
        return 1
    db.set_video(args.video_id, status=dbm.SCRIPT_READY)
    print("Approved; it will be voiced on the next run")
    return 0


def cmd_status(args) -> int:
    s = Settings.load()
    db = dbm.DB(s.db_path)
    print(_deadline_line(s))
    print("Counts:", db.counts() or "none")
    print(f"Narration generated: {fmt_duration(db.total_narration_seconds())}")
    for v in db.list_videos(args.channel):
        d = f"{v['duration_s']:.0f}s" if v["duration_s"] else "-"
        extra = v["error"] or v["note"] or ""
        print(f"{v['id']:>4} {v['channel_id']:<12} {v['status']:<17} {d:>6}  {v['topic'][:50]:<50} {extra[:60]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vf", description="Multi-channel voiceover factory (HeyGen free TTS only)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="verify key, FFmpeg and deadline (no audio generated)").set_defaults(fn=cmd_check)

    sp = sub.add_parser("voices", help="list public HeyGen voices")
    sp.add_argument("--language")
    sp.add_argument("--gender")
    sp.add_argument("--query")
    sp.add_argument("--limit", type=int, default=30)
    sp.set_defaults(fn=cmd_voices)

    sp = sub.add_parser("speak", help="prototype: one real voiceover from a text file")
    sp.add_argument("--text-file")
    sp.add_argument("--text")
    sp.add_argument("--voice", required=True)
    sp.add_argument("--language", default="en")
    sp.add_argument("--out")
    sp.set_defaults(fn=cmd_speak)

    sp = sub.add_parser("channel", help="manage channel profiles")
    sp.add_argument("action", choices=["add", "list", "show", "delete", "import-json"])
    sp.add_argument("--id")
    sp.add_argument("--file")
    sp.add_argument("--name")
    sp.add_argument("--instructions-file")
    sp.add_argument("--reference", action="append")
    sp.add_argument("--audience")
    sp.add_argument("--language")
    sp.add_argument("--minutes", type=float)
    sp.add_argument("--wpm", type=int)
    sp.add_argument("--voice")
    sp.add_argument("--output-dir")
    sp.add_argument("--llm-provider", choices=["openai_compatible", "kiro_cli", "manual"])
    sp.add_argument("--llm-model")
    sp.add_argument("--llm-base-url")
    sp.add_argument("--llm-key-env")
    sp.add_argument("--research-mode", choices=["none", "notes", "search"])
    sp.add_argument("--research-notes-file")
    sp.set_defaults(fn=cmd_channel)

    sp = sub.add_parser("topics", help="import a topic list (txt/md, one topic per line)")
    sp.add_argument("--channel", required=True)
    sp.add_argument("--file", required=True)
    sp.add_argument("--force", action="store_true", help="import even if it looks like a duplicate")
    sp.add_argument("--all-channels", action="store_true", help="check duplicates across all channels")
    sp.set_defaults(fn=cmd_topics)

    sp = sub.add_parser("scripts", help="import finished scripts (txt/md files or folders)")
    sp.add_argument("--channel", required=True)
    sp.add_argument("paths", nargs="+")
    sp.set_defaults(fn=cmd_scripts)

    sp = sub.add_parser("run", help="process the queue (resumes automatically)")
    sp.add_argument("--channel", action="append")
    sp.add_argument("--concurrency", type=int, default=1)
    sp.add_argument("--rpm", type=int, help="requests per minute (documented limit: 30)")
    sp.add_argument("--script-only", action="store_true")
    sp.add_argument("--voice-only", action="store_true")
    sp.add_argument("--retry-failed", action="store_true")
    sp.add_argument("--limit", type=int)
    sp.set_defaults(fn=cmd_run)

    for name in ("pause", "resume", "stop"):
        sub.add_parser(name).set_defaults(fn=cmd_control)

    sp = sub.add_parser("approve", help="release a script held for duplicate review")
    sp.add_argument("video_id", type=int)
    sp.set_defaults(fn=cmd_approve)

    sp = sub.add_parser("status")
    sp.add_argument("--channel")
    sp.set_defaults(fn=cmd_status)

    args = p.parse_args(argv)
    if args.cmd == "channel" and args.action in ("add",) and not args.id:
        p.error("channel add needs --id")
    try:
        return args.fn(args)
    except KeyError as e:
        print(f"Error: {e}")
        return 1
    except (FFmpegError, ValueError) as e:
        print(f"Error: {redact(e)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
