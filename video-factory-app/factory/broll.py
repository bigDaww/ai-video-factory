"""Resolve numbered stills consistently across the preview and export."""
import csv
from pathlib import Path

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}
MOTION_TEMPLATE = 2


def background_track(scenes):
    """Twenty-five contiguous slots, snapping to scene cuts for long projects."""
    total = scenes[-1]["end_frame"]
    edges = [0]
    count = min(25, total)
    if len(scenes) >= count:
        for i in range(1, count):
            low = edges[-1] + 1
            high = len(scenes) - (count - i)
            edges.append(min(range(low, high + 1), key=lambda j: abs(scenes[j]["start_frame"] - i * total / count)))
        frames = [scenes[i]["start_frame"] for i in edges] + [total]
    else:
        frames = [round(i * total / count) for i in range(count + 1)]
    return [{"slot": i + 1, "index": i, "type": "broll_image", "start_frame": start, "end_frame": end}
            for i, (start, end) in enumerate(zip(frames, frames[1:]))]


def image_motion(scene, enabled=True):
    """Return zoom and horizontal crop focus at the first and last frame."""
    if not enabled or not scene["type"].startswith("broll_"):
        return None
    return (
        ((1.00, 0.50), (1.10, 0.50)),
        ((1.08, 0.24), (1.08, 0.76)),
        ((1.10, 0.50), (1.00, 0.50)),
        ((1.08, 0.76), (1.08, 0.24)),
    )[scene["index"] % 4]


def numbered_images(project: Path):
    images = {}
    for path in sorted((project / "broll_images").glob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXT and path.stem.isascii() and path.stem.isdecimal():
            images.setdefault(int(path.stem), path)
    return images


def image_slots(scenes):
    broll = [scene for scene in scenes if scene["type"].startswith("broll_") and not scene.get("library_matched")]
    count = min(25, len(broll))
    return {scene["id"]: i * count // len(broll) + 1 for i, scene in enumerate(broll)}


def write_cues(project, scenes):
    slots = background_track(scenes)
    fps = scenes[-1]["end_frame"] / scenes[-1]["end"]
    folder = project / "broll_images"
    folder.mkdir(exist_ok=True)
    with (folder / "image-cues.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "scene", "start_seconds", "end_seconds", "suggested_visual", "narration"])
        for slot in slots:
            nearby = [s for s in scenes if s["end_frame"] > slot["start_frame"] and s["start_frame"] < slot["end_frame"]]
            cue = next((s for s in nearby if s.get("visual_prompt")), nearby[0])
            writer.writerow([f'{slot["slot"]:02d}', cue["id"], round(slot["start_frame"] / fps, 4),
                             round(slot["end_frame"] / fps, 4), cue.get("visual_prompt", ""), cue["text"]])
