"""Score two or more saved clips with the same clean audio and Oxford SyncNet."""
import argparse
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
sys.path.insert(0, str(UPSTREAM))


def summarize(distances, start_frame, seconds=5):
    import numpy as np

    radius = distances.shape[1] // 2
    frames = np.arange(len(distances)) + start_frame
    valid = (frames >= start_frame + radius) & (frames < start_frame + len(distances) - radius)
    windows = {"whole": valid, "before_join": valid & (frames < 67),
               "across_join": valid & (frames >= 57) & (frames < 83),
               "after_join": valid & (frames >= 72)}
    for second in range(seconds):
        windows[f"{second:02d}s"] = valid & (frames + 2 >= second * 25) & (frames + 2 < (second + 1) * 25)
    results = {}
    for name, mask in windows.items():
        if not mask.any():
            continue
        curve = distances[mask].mean(axis=0)
        best = int(curve.argmin())
        offset = radius - best
        results[name] = {
            "windows": int(mask.sum()),
            "offset_frames_syncnet": offset,
            "offset_ms_syncnet": offset * 40,
            "minimum_distance": float(curve[best]),
            "zero_offset_distance": float(curve[radius]),
            "confidence": float(np.median(curve) - curve[best]),
            "best_at_search_limit": abs(offset) == radius,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=5)
    parser.add_argument("clips", type=Path, nargs="+")
    args = parser.parse_args()
    import torch
    from SyncNetInstance import SyncNetInstance

    torch.set_num_threads(4)
    model = SyncNetInstance(device="cpu")
    model.loadParameters(UPSTREAM / "data/syncnet_v2.model")
    report = {"narration": str(args.audio.resolve()), "fps": 25, "search_frames": 10, "clips": {}}
    with tempfile.TemporaryDirectory(prefix="syncnet-", dir=ROOT) as temp:
        work = Path(temp)
        wav = work / "clean.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(args.audio.resolve()), "-t", str(args.seconds),
                        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True)
        for i, clip in enumerate(args.clips):
            reference = f"clip{i}"
            merged = work / f"{reference}.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip.resolve()), "-i", str(wav),
                            "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", str(merged)], check=True)
            env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
            subprocess.run([sys.executable, "run_pipeline.py", "--videofile", str(merged),
                            "--data_dir", str(work), "--reference", reference],
                           cwd=UPSTREAM, env=env, check=True)
            with (work / "pywork" / reference / "tracks.pckl").open("rb") as f:
                tracks = pickle.load(f)  # Produced locally by the subprocess above.
            if len(tracks) != 1:
                raise RuntimeError(f"{clip.name}: expected one speaking-face track, found {len(tracks)}")
            frames = tracks[0]["track"]["frame"]
            opt = SimpleNamespace(tmp_dir=str(work / "scoring"), reference=reference, vshift=10, batch_size=8)
            with torch.inference_mode():
                _, _, distances = model.evaluate(opt, str(work / "pycrop" / reference / "00000.avi"))
            report["clips"][clip.name] = {"track_first_frame": int(frames[0]),
                                          "track_last_frame": int(frames[-1]),
                                          "scores": summarize(distances, int(frames[0]), args.seconds)}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
