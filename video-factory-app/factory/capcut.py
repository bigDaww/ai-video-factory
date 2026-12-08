"""Prepare editable, frame-timed media for a CapCut project."""
import csv
from pathlib import Path
import shutil

from .config import Settings
from .media import ffmpeg
from .pipeline import Job, run_project
from .profiles import load_profile
from .render import _render_scene, _scene_spec
from .store import Store
from .util import atomic_write_json, read_json, sha256_file, sha256_json


def prepare(project_id, settings, store):
    result = run_project(settings, store, project_id, until_stage="captions")
    if result["status"] != "partial":
        print(result)
        return 1
    project = store.get_project(project_id)
    profile = load_profile(settings.channels_dir, project["channel_id"])
    job = Job(settings, store, project, profile)
    manifest = job.read("timeline/manifest.json")
    root = job.dir / "exports" / "capcut"
    clips = root / "01-image-clips"
    foreground = root / "02-overlay-clips"
    for folder in (clips, foreground):
        folder.mkdir(parents=True, exist_ok=True)
    cache_path = root / "cache.json"
    saved = read_json(cache_path, {}) or {}
    graphics = {"engine": "none"}
    fps = manifest["fps"]
    image_track = manifest["image_track"]
    source_names = []
    for slot in image_track:
        name = f"{slot['slot']:02d}.mp4"
        path = clips / name
        scene = dict(slot, id=f"image-{slot['slot']:02d}", frames=slot["end_frame"] - slot["start_frame"],
                     asset={"kind": "image", "path": slot["path"], "sha256": slot["sha256"],
                            "status": "user" if slot["filled"] else "placeholder"})
        spec = _scene_spec(job, scene, graphics, [slot])
        key = sha256_json(spec)
        if not path.is_file() or saved.get(name) != key:
            temp = path.with_suffix(".part.mp4")
            _render_scene(job, scene, spec, temp)
            temp.replace(path)
            saved[name] = key
            atomic_write_json(cache_path, saved)
        source_names.append(name)
        print(f"Image clip {len(source_names)}/{len(image_track)} ready", flush=True)
    concat = root / "concat.txt"
    concat.write_text("".join(f"file '01-image-clips/{name}'\n" for name in source_names), encoding="utf-8")
    reel_key = sha256_json([saved[name] for name in source_names])
    reel = root / "Background reel.mp4"
    if not reel.is_file() or saved.get("reel") != reel_key:
        part = reel.with_suffix(".part.mp4")
        ffmpeg(["-f", "concat", "-safe", "0", "-i", concat.name, "-c", "copy",
                "-movflags", "+faststart", part.name], cwd=root)
        part.replace(reel)
        saved["reel"] = reel_key
        atomic_write_json(cache_path, saved)
    rows = []
    pending = []
    for scene in manifest["scenes"]:
        asset = scene["asset"]
        if asset["kind"] != "video":
            if scene["type"] == "talking_head":
                pending.append(scene["id"])
            continue
        name = f"{scene['id']}.mp4"
        out = foreground / name
        spec = _scene_spec(job, scene, graphics)
        key = sha256_json(spec)
        if not out.is_file() or saved.get(name) != key:
            temp = out.with_suffix(".part.mp4")
            _render_scene(job, scene, spec, temp)
            temp.replace(out)
            saved[name] = key
            atomic_write_json(cache_path, saved)
        rows.append([name, scene["type"], scene["start_frame"], scene["end_frame"],
                     f"{scene['start_frame'] / fps:.3f}", f"{scene['end_frame'] / fps:.3f}"])
    overlay_names = {row[0] for row in rows}
    for old in foreground.glob("sc*.mp4"):
        if old.name in saved and old.name not in overlay_names:
            old.unlink()
            saved.pop(old.name)
    atomic_write_json(cache_path, saved)
    with (root / "Overlay placement.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "type", "start_frame", "end_frame", "start_seconds", "end_seconds"])
        writer.writerows(rows)
    for source, name in (("audio/voiceover.wav", "Narration.wav"), ("exports/captions.srt", "Captions.srt")):
        path = job.dir / source
        if path.is_file():
            target = root / name
            if not target.is_file() or sha256_file(path) != sha256_file(target):
                shutil.copyfile(path, target)
    (root / "START HERE.txt").write_text(
        f"Set the CapCut project to {fps} fps.\n"
        "Import 01-image-clips and place the clips consecutively in filename order from 00:00.\n"
        "Or use Background reel.mp4 as one clip from 00:00 for a faster start. Use only one of these methods.\n"
        "Add Narration.wav at 00:00. Import Captions.srt if needed.\n"
        "Put 02-overlay-clips on a track above the images at the times in Overlay placement.csv.\n"
        "Missing images are rendered as numbered cards. Add images to broll_images and rebuild this folder.\n"
        f"Avatar slots with no checked or manually supplied clip: {', '.join(pending) or 'none'}.\n",
        encoding="utf-8")
    print(f"CapCut folder: {root}", flush=True)
    return 0


def command(args):
    settings = Settings.load(Path(args.data_dir) if args.data_dir else None)
    return prepare(args.project, settings, Store(settings.db_path))
