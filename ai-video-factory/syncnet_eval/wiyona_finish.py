"""Check pilot avatar sync and build the editable episode composition."""
import argparse
import json
import math
from pathlib import Path
import os
import statistics
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "video-factory-app"))
from factory.studio import composition


def measure(source, audio, report, duration):
    if not report.is_file():
        env = dict(os.environ, TQDM_DISABLE="1")
        subprocess.run([sys.executable, str(HERE / "evaluate.py"), "--seconds", str(math.ceil(duration)),
                        "--audio", str(audio), "--output", str(report), str(source)], env=env, check=True)
    return json.loads(report.read_text(encoding="utf-8"))["clips"][source.name]["scores"]


def sync_scene(project, job):
    scene = job["scene_id"]
    review = project / "avatar_review"
    source = review / f"{scene}.mp4"
    audio = project / job["audio_16k_wav"]
    target = project / job["replace_with"]
    if not source.is_file() or target.is_file():
        return False
    base = measure(source, audio, review / f"{scene}-sync-original.json", job["duration"])
    offsets = {}
    for key, value in base.items():
        if key[:2].isdigit() and value["windows"] >= 10 and value["confidence"] >= 3:
            offset = value["offset_frames_syncnet"]
            if abs(offset) <= 5:
                offsets[int(key[:-1])] = offset
    whole = base["whole"]
    fallback = whole["offset_frames_syncnet"] if whole["confidence"] >= 3 else 0
    fallback = max(-4, min(4, fallback))
    anchors = []
    for second in range(math.ceil(job["duration"])):
        nearby = [offsets[i] for i in range(second - 1, second + 2) if i in offsets]
        shift = statistics.median(nearby) if nearby else fallback
        anchors.append(f"{second + 0.5}:{shift}")
    corrected = review / f"{scene}-retimed.mp4"
    if not corrected.is_file():
        subprocess.run([sys.executable, str(HERE / "retime.py"), str(source), str(corrected), *anchors], check=True)
    post = measure(corrected, audio, review / f"{scene}-sync-retimed.json", job["duration"])
    use_retime = post["whole"]["zero_offset_distance"] < whole["zero_offset_distance"]
    selected = corrected if use_retime else source
    # The episode master owns audio. Hold the final frame for any fractional-frame shortfall.
    temp = target.with_suffix(".part")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(selected), "-map", "0:v:0", "-an",
                    "-vf", "tpad=stop_mode=clone:stop_duration=0.12", "-t", str(job["duration"] + 0.04),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-movflags", "+faststart",
                    "-f", "mp4", str(temp)], check=True)
    temp.replace(target)
    results = {"scene": scene, "used_retime": use_retime, "anchors": anchors,
               "original": whole, "retimed": post["whole"]}
    (review / f"{scene}-selection.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"{scene}: placed {'retimed' if use_retime else 'original'} avatar", flush=True)
    return True



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--compose-only", action="store_true")
    parser.add_argument("--watch", action="store_true", help="Update the composition as images and avatars arrive")
    parser.add_argument("--wait-minutes", type=int, default=0)
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    if args.watch:
        while True:
            composition(project)
            time.sleep(2)
    if not args.compose_only:
        jobs = json.loads((project / "exports/avatar_jobs.json").read_text(encoding="utf-8"))["jobs"]
        deadline = time.monotonic() + args.wait_minutes * 60
        while True:
            for job in jobs:
                sync_scene(project, job)
            remaining = [job["scene_id"] for job in jobs if not (project / job["replace_with"]).is_file()]
            if not remaining or time.monotonic() >= deadline:
                break
            time.sleep(20)
        if remaining and args.wait_minutes:
            raise SystemExit("Avatar scenes still missing: " + ", ".join(remaining))
    composition(project)


if __name__ == "__main__":
    main()
