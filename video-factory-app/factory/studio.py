"""Write or refresh the editable HyperFrames timeline without GPU tooling."""
import argparse
from html import escape
import json
from pathlib import Path
import shutil
import time
from urllib.parse import quote
from uuid import uuid4

from .broll import background_track, image_motion, numbered_images, write_cues
APP_ROOT = Path(__file__).resolve().parent.parent


def composition(project):
    manifest = json.loads((project / "timeline/manifest.json").read_text(encoding="utf-8"))
    images = {slot: path.relative_to(project).as_posix() for slot, path in numbered_images(project).items()}
    cue_sheet = project / "broll_images/image-cues.csv"
    track = background_track(manifest["scenes"])
    if not cue_sheet.exists() or len(cue_sheet.read_text(encoding="utf-8-sig").splitlines()) != len(track) + 1:
        write_cues(project, manifest["scenes"])
    def media(path):
        return quote(path, safe="/")

    root_duration = manifest["scenes"][-1]["end"]
    clips = []
    tweens = []
    fps = manifest["fps"]
    for slot in track:
        number = slot["slot"]
        sid = f"image-{number:02d}"
        start_s = slot["start_frame"] / fps
        duration = (slot["end_frame"] - slot["start_frame"]) / fps
        timing = (f'id="{sid}" class="clip background" data-start="{start_s:.9f}" '
                  f'data-duration="{duration:.9f}" data-track-index="0"')
        if number not in images:
            clips.append(f'<div {timing}><span>Image {number:02d}</span></div>')
            continue
        clips.append(f'<img {timing} src="{media(images[number])}" alt="Image {number:02d}">')
        motion = image_motion(slot, manifest.get("ken_burns", True))
        if motion:
            (z0, x0), (z1, x1) = motion
            start = json.dumps({"scale": z0, "xPercent": round((0.5 - x0) * (z0 - 1) * 100, 5)})
            end = json.dumps({"scale": z1, "xPercent": round((0.5 - x1) * (z1 - 1) * 100, 5),
                              "duration": duration, "ease": "none", "immediateRender": False})
            tweens.append(f'tl.fromTo(document.getElementById({json.dumps(sid)}), {start}, {end}, {start_s:.9f});')
    for scene in manifest["scenes"]:
        sid = scene["id"]
        replacement = f"replacements/{sid}.mp4"
        preview = f"avatar_review/{sid}.mp4"
        if scene["type"] == "talking_head" and not (project / replacement).is_file() and (project / preview).is_file():
            replacement = preview
        is_video = (project / replacement).is_file()
        still = next((f"replacements/{sid}{ext}" for ext in (".png", ".jpg", ".jpeg", ".webp")
                      if (project / f"replacements/{sid}{ext}").is_file()), None)
        asset = scene["asset"]
        if not is_video and not still and asset["kind"] != "video":
            continue
        path = replacement if is_video else still or asset["path"]
        timing = (f'id="{escape(sid)}" class="clip foreground" data-start="{scene["start"]}" '
                  f'data-duration="{scene["duration"]}" data-track-index="1"')
        source = media(path)
        if is_video or (not still and asset["kind"] == "video"):
            clips.append(f'<video {timing} src="{source}" muted playsinline></video>')
        else:
            clips.append(f'<img {timing} src="{source}" alt="{escape(scene["type"])}">')
    visual = "\n".join(clips)
    timeline = ""
    if tweens:
        vendor = APP_ROOT / "tools/node_modules/hyperframes/dist/vendor/npm/gsap@3.15.0/dist/gsap.min.js"
        gsap_url = "https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"
        if vendor.is_file():
            local = project / "assets/gsap.min.js"
            local.parent.mkdir(exist_ok=True)
            if not local.is_file():
                shutil.copyfile(vendor, local)
            gsap_url = "assets/gsap.min.js"
        timeline = f'<script src="{gsap_url}"></script>\n<script>\n' + "\n".join([
            "const tl = gsap.timeline({paused: true});", *tweens,
            "window.__timelines = window.__timelines || {};",
            "window.__timelines.episode = tl;", "</script>"])
    no_timeline = "" if tweens else " data-no-timeline"
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{escape(manifest["topic"])}</title>
<style>
body {{ margin: 0; background: #111820; color: #ffffff; font-family: Arial, sans-serif; }}
[data-composition-id] {{ position: relative; overflow: hidden; }}
.clip {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }}
.foreground {{ z-index: 1; }}
div.background {{ display: grid; place-items: center; background: #111820; font-size: 64px; }}
</style></head><body>
<div id="episode" data-composition-id="episode"{no_timeline} data-start="0" data-duration="{root_duration}"
 data-width="{manifest['width']}" data-height="{manifest['height']}">
{visual}
<audio id="episode-voice" src="audio/voiceover.wav" data-start="0" data-duration="{root_duration}"
 data-track-index="2" data-volume="1"></audio>
</div>
{timeline}
</body></html>
"""
    index = project / "index.html"
    if not index.exists() or index.read_text(encoding="utf-8") != html:
        draft = project / f".index-{uuid4().hex}.tmp"
        draft.write_text(html, encoding="utf-8")
        draft.replace(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        composition(args.project)
        if not args.watch:
            return
        time.sleep(2)


if __name__ == "__main__":
    main()
