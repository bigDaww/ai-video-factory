"""Command line: python -m factory <command>. Runs without Kiro; every step is a plain Python process."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import config
from .batch import run_batch
from .graphics import HYPERFRAMES_VERSION, find_hyperframes
from .pipeline import STAGES, run_project
from .profiles import ChannelProfile, list_profiles, load_profile, new_profile, save_profile
from .store import QUEUED, Store
from .util import FatalError, read_json


def _env(args):
    s = config.Settings.load(Path(args.data_dir) if args.data_dir else None)
    return s, Store(s.db_path)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def cmd_check(args) -> int:
    from .media import find_ffmpeg
    s, _ = _env(args)
    out: dict = {"data_dir": str(s.data_dir), "vf_root": str(config.VF_ROOT)}
    try:
        ff = find_ffmpeg()
        filt = subprocess.run([ff, "-hide_banner", "-filters"], capture_output=True, text=True).stdout
        codecs = subprocess.run([ff, "-hide_banner", "-decoders"], capture_output=True, text=True).stdout
        out["ffmpeg"] = {"path": ff, "subtitles_filter (captions)": " subtitles " in filt,
                         "zoompan": " zoompan " in filt, "sidechaincompress": " sidechaincompress " in filt,
                         "libvpx-vp9 decoder (HyperFrames alpha)": "libvpx-vp9" in codecs}
    except Exception as e:  # noqa: BLE001
        out["ffmpeg"] = f"missing: {e}"
    node = shutil.which("node")
    out["node"] = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip() if node else None
    out["hyperframes_cli"] = find_hyperframes() or (f"not installed (optional): npm.cmd install --prefix tools "
                                                    f"hyperframes@{HYPERFRAMES_VERSION}")
    from vf.config import Settings as VfSettings
    vs = VfSettings.load(root=config.VF_ROOT, data_dir=s.vf_data_dir)
    out["heygen"] = {"api_key_set": bool(vs.heygen_api_key), "free_offer_deadline": vs.deadline.isoformat(),
                     "hours_left": round(vs.time_left().total_seconds() / 3600, 1)}
    out["channels"] = {}
    for cid in list_profiles(s.channels_dir):
        try:
            p = load_profile(s.channels_dir, cid)
            import os
            out["channels"][cid] = {"valid": True, "llm": p.providers.llm if p.providers.llm == "mock" else p.script.llm.provider,
                                    "tts": p.providers.tts, "image": p.providers.image,
                                    "image_key_set": p.providers.image != "openai_images"
                                    or bool(os.environ.get(p.providers.image_api_key_env))}
        except Exception as e:  # noqa: BLE001
            out["channels"][cid] = {"valid": False, "error": str(e)[:300]}
    _print(out)
    return 0


def cmd_channel(args) -> int:
    s, _ = _env(args)
    if args.action == "list":
        for cid in list_profiles(s.channels_dir):
            print(cid)
        return 0
    if args.action in ("show", "validate"):
        p = load_profile(s.channels_dir, args.id)
        _print(json.loads(p.model_dump_json()) if args.action == "show" else {"valid": True, "id": p.id})
        return 0
    from vf.models import ChannelConfig, LLMSettings
    if args.from_vf:  # reuse script settings from the voiceover factory's own database
        from vf.config import Settings as VfSettings
        from vf.db import DB
        vs = VfSettings.load(root=config.VF_ROOT)
        script = DB(vs.db_path).get_channel(args.from_vf).model_copy(update={"id": args.id})
        if args.voice:
            script = script.model_copy(update={"voice_id": args.voice})
    else:
        instructions = Path(args.instructions_file).read_text(encoding="utf-8") if args.instructions_file else ""
        llm = LLMSettings(provider=args.llm_provider, model=args.llm_model or "", base_url=args.llm_base_url or "",
                          api_key_env=args.llm_key_env)
        script = ChannelConfig(id=args.id, name=args.name or args.id, instructions=instructions,
                               voice_id=args.voice or "", video_minutes=args.minutes, words_per_minute=args.wpm,
                               audience=args.audience or "", language=args.language, llm=llm)
    # build with neutral providers, then apply the requested ones and validate the whole profile once
    base = new_profile(args.id, args.name or script.name, llm="mock", tts="mock", image="mock", host_name=args.host,
                       talking_head_ratio=args.talking_head, minutes=script.video_minutes)
    p = base.model_copy(update={"script": script, "providers": base.providers.model_copy(
        update={"llm": args.llm, "tts": args.tts, "image": args.image})})
    p = ChannelProfile.model_validate(json.loads(p.model_dump_json()))  # raises with a clear message if invalid
    path = save_profile(s.channels_dir, p)
    print(f"Saved {path}. Edit it to set hosts, visual style, scene mix, music, budget and providers.")
    return 0


def _new_project(s, st: Store, channel: str, topic: str, script: str | None, vo: str | None) -> dict:
    load_profile(s.channels_dir, channel)
    p = st.add_project(channel, topic, s.projects_dir)
    d = Path(p["dir"])
    (d / "inputs").mkdir(parents=True, exist_ok=True)
    (d / "replacements").mkdir(parents=True, exist_ok=True)
    if script:
        shutil.copyfile(script, d / "inputs" / "script.txt")
    if vo:
        shutil.copyfile(vo, d / "inputs" / f"voiceover{Path(vo).suffix.lower()}")
    return p


def cmd_new(args) -> int:
    s, st = _env(args)
    p = _new_project(s, st, args.channel, args.topic, args.script, args.voiceover)
    print(f"Created {p['id']} ({p['dir']}). Run: python -m factory run --project {p['id']}")
    return 0


def cmd_topics(args) -> int:
    from vf.dedupe import topic_similarity
    from vf.importer import parse_topics
    s, st = _env(args)
    load_profile(s.channels_dir, args.channel)
    topics = parse_topics(Path(args.file).read_text(encoding="utf-8"))
    existing = [p["topic"] for p in st.list_projects(args.channel)]
    added, skipped = [], []
    for t in topics:
        dup = max(((topic_similarity(t, e), e) for e in existing), default=(0, None))
        if dup[0] >= 0.8 and not args.force:
            skipped.append({"topic": t, "similar_to": dup[1], "score": round(dup[0], 2)})
            continue
        added.append(_new_project(s, st, args.channel, t, None, None)["id"])
        existing.append(t)
    _print({"added": added, "skipped_duplicates": skipped})
    return 0


def cmd_run(args) -> int:
    s, st = _env(args)
    kw = {"from_stage": args.from_stage, "until_stage": args.until_stage, "force": args.force}
    try:
        if args.project and not args.queue:
            results = [run_project(s, st, pid, **kw) for pid in args.project]
            _print(results)
            return 0 if all(r["status"] in ("done", "partial") for r in results) else 1
        stats = run_batch(s, st, channel_ids=args.channel, project_ids=args.project, limit=args.limit,
                          retry_failed=args.retry_failed, **kw)
    except FatalError as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    _print(stats)
    return 2 if stats["fatal_error"] else 0 if not stats["failed"] else 1


def cmd_status(args) -> int:
    s, st = _env(args)
    if args.project:
        p = st.get_project(args.project)
        p["stages"] = {r["stage"]: {k: r[k] for k in ("status", "elapsed_s", "attempts", "error")} for r in st.stages(p["id"])}
        p["spend_usd"] = round(st.project_spend(p["id"]), 4)
        p["recent_events"] = [f"{e['ts']} {e['level']} {e['stage']}: {e['message']}" for e in st.events(p["id"], 15)]
        _print(p)
        return 0
    rows = st.list_projects(args.channel)
    for p in rows:
        print(f"{p['id']:<60} {p['status']:<12} {p['stage'] or '-':<9} {(p['error'] or '')[:80]}")
    counts: dict = {}
    for p in rows:
        counts[p["status"]] = counts.get(p["status"], 0) + 1
    print(json.dumps(counts))
    return 0


def cmd_scenes(args) -> int:
    s, st = _env(args)
    d = Path(st.get_project(args.project)["dir"])
    m = read_json(d / "timeline" / "manifest.json")
    if not m:
        print("No manifest yet; run the project at least to the 'assets' stage.")
        return 1
    for sc in m["scenes"]:
        print(f"{sc['id']}  {sc['start']:8.2f}-{sc['end']:8.2f}  {sc['type']:<15} {sc['asset']['status']:<11} "
              f"{sc['text'][:70]}")
    print(json.dumps(m["stats"]["by_type"]) + f"  talking head {m['stats']['talking_head_ratio']:.1%}")
    return 0


def cmd_replace(args) -> int:
    from .assets import IMAGE_EXT, VIDEO_EXT
    s, st = _env(args)
    p = st.get_project(args.project)
    d = Path(p["dir"])
    m = read_json(d / "timeline" / "manifest.json") or {"scenes": []}
    if args.scene not in {sc["id"] for sc in m["scenes"]}:
        print(f"Unknown scene '{args.scene}'. List them with: python -m factory scenes --project {args.project}")
        return 2
    src = Path(args.file)
    ext = src.suffix.lower()
    if ext not in VIDEO_EXT | IMAGE_EXT:
        print(f"Unsupported file type {ext}; use one of {sorted(VIDEO_EXT | IMAGE_EXT)}")
        return 2
    rep = d / "replacements"
    rep.mkdir(parents=True, exist_ok=True)
    for old in rep.glob(f"{args.scene}.*"):
        old.unlink()
    shutil.copyfile(src, rep / f"{args.scene}{ext}")
    print(f"Saved replacements/{args.scene}{ext}. Run: python -m factory run --project {args.project} "
          "(only changed scenes are re-rendered)")
    if p["status"] == "done":
        st.set_project(p["id"], status=QUEUED)
    return 0


def cmd_costs(args) -> int:
    s, st = _env(args)
    rows = st.costs(args.project)
    total: dict = {}
    for r in rows:
        if not r["cache_hit"]:
            total[r["category"]] = round(total.get(r["category"], 0) + r["usd"], 4)
    _print({"entries": len(rows), "usd_by_category": total, "usd_total": round(sum(total.values()), 4),
            "fixture_entries": sum(r["fixture"] for r in rows), "cache_hits": sum(r["cache_hit"] for r in rows)})
    return 0


def cmd_demo(args) -> int:
    """Full pipeline with mock providers only (no network, no cost). Output is labelled as a test fixture."""
    s, st = _env(args)
    p = new_profile("demo", "Demo (mock providers)", llm="mock", tts="mock", image="mock", host_name="Demo Host",
                    minutes=args.minutes)
    p = p.model_copy(update={"render": p.render.model_copy(update={"width": args.width, "height": args.height,
                                                                    "preset": "ultrafast",
                                                                    "graphics_engine": args.graphics})})
    p.script.instructions = "Mock channel for pipeline tests."
    save_profile(s.channels_dir, ChannelProfile.model_validate(json.loads(p.model_dump_json())))
    proj = _new_project(s, st, "demo", args.topic, None, None)
    res = run_project(s, st, proj["id"])
    _print(res)
    return 0 if res["status"] == "done" else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m factory", description="Automated long-form YouTube production")
    ap.add_argument("--data-dir", help="defaults to video-factory-app/data (or FACTORY_DATA_DIR)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    from .production import register
    register(sub)
    from .capcut import command as capcut_command
    capcut = sub.add_parser("capcut", help="build a CapCut import folder from a saved project")
    capcut.add_argument("--project", required=True)
    capcut.set_defaults(fn=capcut_command)
    sub.add_parser("check", help="tools, keys and channel profiles").set_defaults(fn=cmd_check)

    c = sub.add_parser("channel", help="create, list, show or validate channel profiles")
    c.add_argument("action", choices=["new", "list", "show", "validate"])
    c.add_argument("--id")
    c.add_argument("--name")
    c.add_argument("--from-vf", help="copy script settings from a voiceover-factory channel id")
    c.add_argument("--instructions-file")
    c.add_argument("--voice", help="HeyGen voice id")
    c.add_argument("--host", default="Host", help="host display name")
    c.add_argument("--audience")
    c.add_argument("--language", default="en")
    c.add_argument("--minutes", type=float, default=10)
    c.add_argument("--wpm", type=int, default=150)
    c.add_argument("--talking-head", type=float, default=0.30, help="share of runtime on the host (0-1)")
    c.add_argument("--llm", choices=["channel", "mock"], default="channel")
    c.add_argument("--llm-provider", choices=["openai_compatible", "kiro_cli", "manual"], default="manual")
    c.add_argument("--llm-model")
    c.add_argument("--llm-base-url")
    c.add_argument("--llm-key-env", default="LLM_API_KEY")
    c.add_argument("--tts", choices=["heygen", "existing", "mock"], default="heygen")
    c.add_argument("--image", choices=["openai_images", "mock", "none"], default="mock")
    c.set_defaults(fn=cmd_channel)

    n = sub.add_parser("new", help="create one video project")
    n.add_argument("--channel", required=True)
    n.add_argument("--topic", required=True)
    n.add_argument("--script", help="finished script (optional; '## Title' lines mark chapters)")
    n.add_argument("--voiceover", help="existing narration audio (for tts 'existing')")
    n.set_defaults(fn=cmd_new)

    t = sub.add_parser("topics", help="queue one project per topic (one per line)")
    t.add_argument("--channel", required=True)
    t.add_argument("--file", required=True)
    t.add_argument("--force", action="store_true", help="add near-duplicate topics too")
    t.set_defaults(fn=cmd_topics)

    r = sub.add_parser("run", help="run projects (resumes; unchanged stages are skipped)")
    r.add_argument("--project", action="append", help="run these projects directly (repeatable)")
    r.add_argument("--channel", action="append", help="batch only these channels (repeatable)")
    r.add_argument("--queue", action="store_true", help="with --project: only if they are queued")
    r.add_argument("--limit", type=int)
    r.add_argument("--retry-failed", action="store_true")
    r.add_argument("--from-stage", choices=STAGES, help="force this stage and later ones to re-run")
    r.add_argument("--until-stage", choices=STAGES, help="stop after this stage")
    r.add_argument("--force", action="store_true", help="re-run every stage (cached images and voice are reused)")
    r.set_defaults(fn=cmd_run)

    stt = sub.add_parser("status", help="queue overview or one project's stages and events")
    stt.add_argument("--project")
    stt.add_argument("--channel")
    stt.set_defaults(fn=cmd_status)

    sc = sub.add_parser("scenes", help="list a project's scenes and asset status")
    sc.add_argument("--project", required=True)
    sc.set_defaults(fn=cmd_scenes)

    rp = sub.add_parser("replace", help="replace one scene's footage (placeholder or otherwise)")
    rp.add_argument("--project", required=True)
    rp.add_argument("--scene", required=True)
    rp.add_argument("--file", required=True)
    rp.set_defaults(fn=cmd_replace)

    co = sub.add_parser("costs", help="cost ledger summary")
    co.add_argument("--project")
    co.set_defaults(fn=cmd_costs)

    dm = sub.add_parser("demo", help="end-to-end run with mock providers (no network, no cost)")
    dm.add_argument("--minutes", type=float, default=1.0)
    dm.add_argument("--topic", default="7 Things You Should Never Plug Into a Power Strip")
    dm.add_argument("--width", type=int, default=1280)
    dm.add_argument("--height", type=int, default=720)
    dm.add_argument("--graphics", choices=["auto", "hyperframes", "ffmpeg"], default="ffmpeg")
    dm.set_defaults(fn=cmd_demo)

    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    if args.cmd == "channel" and args.action != "list" and not args.id:
        ap.error("--id is required")
    try:
        return args.fn(args)
    except (KeyError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
