"""Assets stage: one asset per scene, written into the versioned scene manifest.

Resolution order per scene:
  1. replacements/<scene_id>.<ext>   (your file: video or image; survives every re-run)
  2. generated: B-roll image (provider, cached by prompt) or graphic card
  3. placeholder: labelled, duration-matched frame for talking-head and AI-video scenes (and images when no
     image provider is configured or generation failed)
Talking-head scenes also get a 16 kHz mono narration slice and an entry in exports/avatar_jobs.json, and AI-video
scenes an entry in exports/ai_video_jobs.json, so the footage can be produced later and dropped into replacements/.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from . import graphics_draw as gd
from .broll import background_track, numbered_images, write_cues
from .library import FootageLibrary
from .media import ffmpeg
from .providers import ImageError, make_image_provider
from .util import atomic_write_json, read_json, sha256_file, sha256_json, utcnow

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}
SCHEMA_VERSION = 1
LABELS = {"talking_head": "PLACEHOLDER: TALKING HEAD", "broll_ai_video": "PLACEHOLDER: AI VIDEO CLIP",
          "broll_image": "PLACEHOLDER: IMAGE NEEDED"}


def find_replacement(project_dir: Path, scene_id: str) -> Path | None:
    for p in sorted((project_dir / "replacements").glob(f"{scene_id}.*")):
        if p.suffix.lower() in VIDEO_EXT | IMAGE_EXT:
            return p
    return None


def replacements_fingerprint(project_dir: Path) -> list:
    d = project_dir / "replacements"
    paths = [p for p in d.glob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXT | IMAGE_EXT]
    paths.extend(numbered_images(project_dir).values())
    return sorted([p.relative_to(project_dir).as_posix(), sha256_file(p)] for p in paths)


def _rel(project_dir: Path, p: Path) -> str:
    return Path(p).resolve().relative_to(project_dir.resolve()).as_posix()


def run(job) -> dict:
    d, prof = job.dir, job.profile
    w, h = prof.render.width, prof.render.height
    plan = job.read("timeline/plan.json")
    library_assets = {}
    if prof.video_library:
        library = FootageLibrary(prof.video_library, d)
        for scene in plan["scenes"]:
            sid = scene["id"]
            if scene["type"] == "broll_ai_video" and not find_replacement(d, sid):
                match = library.match(scene, w, h, prof.render.fps)
                if match:
                    library_assets[sid] = match
                    scene["library_matched"] = True
    images = numbered_images(d)
    track = background_track(plan["scenes"])
    for slot in track:
        number = slot["slot"]
        image = images.get(number)
        if image is None:
            image = d / "assets" / "placeholders" / f"image-{number:02d}.png"
            if not image.is_file():
                gd.placeholder(image, w, h, label=f"IMAGE {number:02d}", scene_id=f"image-{number:02d}",
                               start=slot["start_frame"] / prof.render.fps, end=slot["end_frame"] / prof.render.fps,
                               text="Add a numbered image to the B-roll folder.")
        slot.update(path=_rel(d, image), sha256=sha256_file(image), filled=number in images)
    write_cues(d, plan["scenes"])
    old = read_json(d / "timeline" / "manifest.json", {}) or {}
    provider = None
    avatar_jobs, ai_jobs, counts = [], [], {"user": 0, "generated": 0, "placeholder": 0, "fixture": 0}
    image_cache = job.settings.cache_dir / "images"
    prev_sha = None
    for s in plan["scenes"]:
        sid, kind = s["id"], s["type"]
        rep = find_replacement(d, sid)
        if rep:
            asset = {"kind": "video" if rep.suffix.lower() in VIDEO_EXT else "image", "path": _rel(d, rep),
                     "status": "user", "provider": "user", "fixture": False}
        elif sid in library_assets:
            asset = library_assets[sid]
        elif kind == "graphic":
            out = d / "assets" / "graphics" / f"{sid}.png"
            gd.graphic_card(out, w, h, headline=s.get("headline") or s["section_title"], body=s["text"], style=prof.style)
            asset = {"kind": "image", "path": _rel(d, out), "status": "generated", "provider": "graphics", "fixture": False}
        elif kind == "broll_image" and prof.providers.image != "none":
            if provider is None:
                provider = make_image_provider(prof)
            key = sha256_json({"p": provider.name, "m": prof.providers.image_model, "size": prof.providers.image_size,
                               "q": prof.providers.image_quality, "prompt": s["visual_prompt"], "wh": [w, h]})
            cached = image_cache / f"{key[:32]}.png"
            out = d / "assets" / "images" / f"{sid}.png"
            asset = None
            if cached.exists():
                job.cost("image", provider.name, usd=0.0, units=1, unit="image", cache_hit=True,
                         fixture=provider.fixture, note=sid)
            else:
                try:
                    job.budget_check(provider.cost_usd, f"image for {sid}")
                    meta = provider.generate(s["visual_prompt"], cached, w, h)
                    job.cost("image", provider.name, usd=provider.cost_usd, units=1, unit="image",
                             fixture=provider.fixture, free=provider.cost_usd == 0, note=sid)
                    job.log(f"{sid}: image generated ({meta.get('model')})")
                except (ImageError, ValueError) as e:
                    job.log(f"{sid}: image generation failed ({e}); using a placeholder", level="WARN")
                    asset = {"error": str(e)[:300]}
            if cached.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cached, out)
                asset = {"kind": "image", "path": _rel(d, out), "status": "fixture" if provider.fixture else "generated",
                         "provider": provider.name, "fixture": provider.fixture}
            elif asset is not None:  # failed: fall through to a placeholder carrying the error
                err = asset["error"]
                out = d / "assets" / "placeholders" / f"{sid}.png"
                gd.placeholder(out, w, h, label="PLACEHOLDER: IMAGE FAILED", scene_id=sid, start=s["start"],
                               end=s["end"], text=s["text"], detail=f"Prompt: {s['visual_prompt']}")
                asset = {"kind": "image", "path": _rel(d, out), "status": "placeholder", "provider": "placeholder",
                         "fixture": False, "error": err}
        else:
            detail = ""
            if kind == "talking_head":
                a = s.get("acting", {})
                detail = f"Host: {prof.host.name}. Direction: {a.get('emotion', '')}; {a.get('framing', '')}."
            else:
                detail = f"Prompt: {s.get('visual_prompt', '')}"
            out = d / "assets" / "placeholders" / f"{sid}.png"
            gd.placeholder(out, w, h, label=LABELS.get(kind, "PLACEHOLDER"), scene_id=sid, start=s["start"],
                           end=s["end"], text=s["text"], detail=detail)
            asset = {"kind": "image", "path": _rel(d, out), "status": "placeholder", "provider": "placeholder",
                     "fixture": False}
        asset["sha256"] = sha256_file(d / asset["path"])
        if prev_sha and asset["sha256"] == prev_sha and asset["status"] != "placeholder":
            job.log(f"{sid}: same asset as the previous scene", level="WARN")
        prev_sha = asset["sha256"]
        s["asset"] = asset
        counts["fixture" if asset.get("fixture") else asset["status"]] = \
            counts.get("fixture" if asset.get("fixture") else asset["status"], 0) + 1
        if kind == "talking_head":
            wav = d / "assets" / "avatar_audio" / f"{sid}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            ffmpeg(["-ss", f"{s['start']:.4f}", "-t", f"{s['duration']:.4f}", "-i", str(d / "audio" / "voiceover.wav"),
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)])
            avatar_jobs.append({"scene_id": sid, "start": s["start"], "end": s["end"], "duration": s["duration"],
                                "frames": s["frames"], "fps": prof.render.fps, "audio_16k_wav": _rel(d, wav),
                                "text": s["text"], "host": prof.host.model_dump(), "acting": s.get("acting", {}),
                                "replace_with": f"replacements/{sid}.mp4", "status": asset["status"]})
        elif kind == "broll_ai_video":
            ai_jobs.append({"scene_id": sid, "start": s["start"], "end": s["end"], "duration": s["duration"],
                            "frames": s["frames"], "fps": prof.render.fps, "prompt": s.get("visual_prompt", ""),
                            "text": s["text"], "replace_with": f"replacements/{sid}.mp4", "status": asset["status"]})
    manifest = {"schema_version": SCHEMA_VERSION, "version": int(old.get("version", 0)) + 1, "updated_at": utcnow(),
                "project_id": job.project["id"], "channel_id": prof.id, "topic": job.project["topic"],
                "width": w, "height": h, "fps": prof.render.fps, "audio": "audio/voiceover.wav",
                "ken_burns": prof.style.ken_burns,
                "image_track": track,
                "stats": plan["stats"] | {"assets": counts}, "scenes": plan["scenes"]}
    validate(manifest)
    volatile = ("version", "updated_at")
    if {k: v for k, v in manifest.items() if k not in volatile} != {k: v for k, v in old.items() if k not in volatile}:
        atomic_write_json(d / "timeline" / "manifest.json", manifest)  # unchanged content keeps the old version
    else:
        manifest["version"] -= 1
    atomic_write_json(d / "exports" / "avatar_jobs.json", {"note": "Talking-head scenes to produce. Render each at "
                      "the given duration and fps, save it as replace_with, then run the project again; only those "
                      "scenes are re-rendered.", "jobs": avatar_jobs})
    atomic_write_json(d / "exports" / "ai_video_jobs.json", {"note": "AI B-roll clips to produce (no audio "
                      "needed). Save each as replace_with and run the project again.", "jobs": ai_jobs})
    return {"scenes": len(plan["scenes"]), **counts, "manifest_version": manifest["version"]}


def validate(m: dict) -> None:
    """Contiguous frames from 0 to the end, positive lengths, an asset per scene (R13.2)."""
    f = 0
    for s in m["scenes"]:
        if s["start_frame"] != f:
            raise ValueError(f"{s['id']}: gap or overlap at frame {f} (starts at {s['start_frame']})")
        if s["frames"] <= 0:
            raise ValueError(f"{s['id']}: empty scene")
        if "asset" not in s:
            raise ValueError(f"{s['id']}: no asset")
        f = s["end_frame"]
    if f != m["stats"]["frames"]:
        raise ValueError(f"Scenes end at frame {f}, narration has {m['stats']['frames']} frames")
