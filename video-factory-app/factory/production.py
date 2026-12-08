"""Coordinate the factory stages, Modal avatars, and the local finishing tools."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .broll import background_track, numbered_images
from .config import APP_ROOT
from .pipeline import run_project
from .profiles import load_profile, save_profile
from .studio import composition
from .util import atomic_write_json, sha256_file


AVATAR_ROOT = APP_ROOT.parent / "ai-video-factory"
SYNC_ROOT = AVATAR_ROOT / "syncnet_eval"


def save_voiceover(settings, store, project):
    pid = project["id"]
    folder = Path(project["dir"])
    print(f"Project: {pid}", flush=True)
    master = folder / "audio/voiceover.wav"
    files = ("script/sections.json", "audio/voice.json", "audio/voiceover.wav")
    row = store.stage(pid, "voice")
    if not row or row["status"] != "done" or not all((folder / rel).is_file() for rel in files):
        result = run_project(settings, store, pid, until_stage="voice")
        if result["status"] != "partial":
            print(result, flush=True)
            return False
    atomic_write_json(folder / "inputs/saved_voice.json", {rel: sha256_file(folder / rel) for rel in files})
    print(f"Voiceover saved: {master}", flush=True)
    return True


def voice_queue(args, settings, store):
    from .cli import _new_project
    from vf.textprep import normalize_topic

    load_profile(settings.channels_dir, args.channel)
    existing = {normalize_topic(p["topic"]): p for p in reversed(store.list_projects(args.channel))}
    queue = {}
    for title in args.topic:
        title = title.strip()
        key = normalize_topic(title)
        if key and key not in queue:
            project = existing.get(key)
            if not project:
                project = _new_project(settings, store, args.channel, title, None, None)
                atomic_write_json(Path(project["dir"]) / "inputs/production.json", {"avatar_clip_limit": 5})
            queue[key] = project
    if not queue:
        raise ValueError("Enter at least one title.")
    print(f"Voiceover queue: {len(queue)} project(s).", flush=True)
    completed = sum(save_voiceover(settings, store, project) for project in queue.values())
    print(f"Voiceovers ready: {completed} of {len(queue)}.", flush=True)
    return 0 if completed == len(queue) else 1


def configure(args, settings):
    profile = load_profile(settings.channels_dir, args.channel)
    host_video = Path(args.video).expanduser().resolve(strict=True) if args.video else None
    if host_video and (not host_video.is_file() or host_video.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".m4v"}):
        raise ValueError("TBDub needs a reference video")
    if args.library is not None:
        library = Path(args.library).expanduser().resolve(strict=True) if args.library else None
        if library and not library.is_dir():
            raise ValueError("Choose a folder for the video library")
        profile.video_library = str(library) if library else ""
    host_id = args.host_id or profile.default_host
    from .profiles import Host
    current = next((host for host in profile.hosts if host.id == host_id), Host(id=host_id, name=host_id))
    host = current.model_copy(update={"reference_videos": [str(host_video)] if host_video else current.reference_videos,
                                      "voice_id": args.voice or current.voice_id,
                                      "name": args.host_name or current.name})
    profile.hosts = [item for item in profile.hosts if item.id != host_id] + [host]
    profile.default_host = host_id
    if args.script_provider == "kiro_cli":
        profile.script.llm = profile.script.llm.model_copy(update={
            "provider": "kiro_cli", "model": args.llm_model or "claude-opus-5.5",
            "api_key_env": "KIRO_API_KEY"})
        profile.providers.llm = "channel"
    elif args.script_provider == "manual":
        profile.script.llm = profile.script.llm.model_copy(update={"provider": "manual", "model": ""})
        profile.providers.llm = "channel"
    elif args.llm_model:
        profile.script.llm = profile.script.llm.model_copy(update={
            "provider": "openai_compatible", "model": args.llm_model, "base_url": args.llm_base_url,
            "api_key_env": args.llm_key_env})
        profile.providers.llm = "channel"
    if args.heygen:
        if not profile.voice_id:
            raise ValueError("Provide the channel's HeyGen voice ID")
        profile.providers.tts = "heygen"
    if args.speed is not None:
        if not 0.75 <= args.speed <= 1.25:
            raise ValueError("Voice speed must be between 0.75 and 1.25")
        profile.script.speed = args.speed
    print(save_profile(settings.channels_dir, profile))
    return 0


def run(args, settings, store):
    from .cli import _new_project

    if args.project:
        project = store.get_project(args.project)
        inputs = Path(project["dir"]) / "inputs"
        inputs.mkdir(exist_ok=True)
        for supplied, name in ((args.script, "script.txt"), (args.voiceover, None)):
            if supplied:
                source = Path(supplied).resolve(strict=True)
                destination = inputs / (name or f"voiceover{source.suffix.lower()}")
                if destination.exists() and source.read_bytes() != destination.read_bytes():
                    raise ValueError(f"{destination.name} already exists. Use a new project to change production inputs.")
                if not destination.exists():
                    shutil.copyfile(source, destination)
    else:
        if not args.channel or not args.topic:
            raise ValueError("Provide --channel and --topic, or resume with --project")
        project = _new_project(settings, store, args.channel, args.topic, args.script, args.voiceover)
        atomic_write_json(Path(project["dir"]) / "inputs/production.json", {"avatar_clip_limit": 5})
    pid = project["id"]
    folder = Path(project["dir"]).resolve()
    if args.voice_only:
        return 0 if save_voiceover(settings, store, project) else 1
    print(f"Project: {pid}", flush=True)
    profile = load_profile(settings.channels_dir, project["channel_id"])
    if sys.platform == "darwin" and not profile.video_library:
        raise ValueError("Select a video library folder in Channels & avatars before producing on Mac.")
    result = run_project(settings, store, pid, until_stage="captions" if profile.video_library else "graphics")
    if result["status"] != "partial":
        print(result)
        return 1
    manifest = json.loads((folder / "timeline/manifest.json").read_text(encoding="utf-8"))
    voice = json.loads((folder / "audio/voice.json").read_text(encoding="utf-8"))
    jobs = json.loads((folder / "exports/avatar_jobs.json").read_text(encoding="utf-8"))["jobs"]
    sync_python = SYNC_ROOT / ".venv/Scripts/python.exe"
    avatar_python = AVATAR_ROOT / ".venv/Scripts/python.exe"
    finish = [str(sync_python), "-B", str(SYNC_ROOT / "wiyona_finish.py"), str(folder)]
    composition(folder)
    print(f"Image folder: {folder / 'broll_images'}", flush=True)
    print(f"Actual narration: {voice['duration_s']:.1f}s / target {voice['target_s']:.1f}s", flush=True)
    if not profile.video_library and abs(voice["duration_s"] / voice["target_s"] - 1) > 0.05 and not args.accept_runtime:
        print(f"Paused before avatar spend. Accept the current length with --project {pid} --accept-runtime.")
        return 0
    missing_avatars = [job for job in jobs if not (folder / job["replace_with"]).is_file()]
    production_group = f"production:{folder.name}"
    if not profile.video_library and missing_avatars and args.approve_spend is not None:
        if not math.isfinite(args.approve_spend) or not 0 < args.approve_spend <= profile.budget.max_usd_per_video:
            raise ValueError(f"Avatar authorization must be within the channel's ${profile.budget.max_usd_per_video:.2f} cap")
        if not profile.host.reference_videos:
            raise ValueError(f"Configure a reference video for {profile.host.name} before generating")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        batch = subprocess.run([str(avatar_python), "-u", "-B", "-m", "tbdub_test.wiyona_pilot", "--approve-spend",
                        "--project", str(folder), "--host", profile.host.reference_videos[0],
                        "--budget", str(args.approve_spend)], cwd=AVATAR_ROOT, env=env)
        subprocess.run(finish, check=True)
        batch.check_returncode()
    elif not profile.video_library and any((folder / "avatar_review" / f"{job['scene_id']}.mp4").is_file()
                                           for job in missing_avatars):
        subprocess.run(finish, check=True)
    missing_avatars = [job["scene_id"] for job in jobs if not (folder / job["replace_with"]).is_file()]
    missing_images = sorted({slot["slot"] for slot in background_track(manifest["scenes"])} - numbered_images(folder).keys())
    if (missing_avatars or missing_images) and not args.allow_placeholders:
        print(f"Paused. Avatar slots pending: {missing_avatars}. Image numbers pending: {missing_images}.")
        print(f"Resume with --project {pid}. Use --allow-placeholders for a preview.")
        return 0
    ledger_path = AVATAR_ROOT / "data/budget_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if not profile.video_library and ledger_path.exists() else {"entries": []}
    entries = [entry for entry in ledger["entries"] if entry["group"] == production_group
               or (pid == "wiyona-0001-how-to-stay-warm-this-winter" and entry["group"] == "wiyona-winter-pilot")]
    atomic_write_json(folder / "exports/avatar_costs.json", {
        "estimated_compute_usd": round(sum(entry["actual_usd"] or 0 for entry in entries), 6),
        "open_reservation_usd": round(sum(entry["reserved_usd"] for entry in entries if entry["status"] == "reserved"), 6),
        "entries": len(entries)})
    result = run_project(settings, store, pid)
    composition(folder)
    print(result)
    return 0 if result["status"] == "done" else 1


def register(sub):
    profile = sub.add_parser("avatar", help="set the reference video and optional voice for one channel host")
    profile.add_argument("--channel", required=True)
    profile.add_argument("--video")
    profile.add_argument("--library", help="Use local footage from this folder instead of generating avatars")
    profile.add_argument("--host-id")
    profile.add_argument("--host-name")
    profile.add_argument("--voice")
    profile.add_argument("--heygen", action="store_true")
    profile.add_argument("--speed", type=float)
    profile.add_argument("--llm-model")
    profile.add_argument("--script-provider", choices=["manual", "openai_compatible", "kiro_cli"])
    profile.add_argument("--llm-base-url", default="https://api.openai.com/v1")
    profile.add_argument("--llm-key-env", default="LLM_API_KEY")
    profile.set_defaults(fn=lambda args: dispatch(args, configure))
    cmd = sub.add_parser("produce", help="prepare or resume a topic through narration, avatars, images and export")
    for option in ("channel", "topic", "project", "script", "voiceover"):
        cmd.add_argument(f"--{option}")
    cmd.add_argument("--approve-spend", type=float, metavar="USD")
    cmd.add_argument("--accept-runtime", action="store_true")
    cmd.add_argument("--allow-placeholders", action="store_true")
    cmd.add_argument("--voice-only", action="store_true")
    cmd.set_defaults(fn=lambda args: dispatch(args, run, use_store=True))
    queue = sub.add_parser("voice-queue", help="save scripts and narration for multiple titles")
    queue.add_argument("--channel", required=True)
    queue.add_argument("--topic", required=True, action="append")
    queue.set_defaults(fn=lambda args: dispatch(args, voice_queue, use_store=True))


def dispatch(args, fn, *, use_store=False):
    from .cli import _env
    settings, store = _env(args)
    try:
        return fn(args, settings, store) if use_store else fn(args, settings)
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Production stopped: {exc}")
        return 1
