"""FFmpeg helpers. FFmpeg is located by vf.audio.find_ffmpeg (FFMPEG_PATH, PATH, then imageio-ffmpeg)."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from . import config  # noqa: F401
from vf.audio import find_ffmpeg, media_duration, merge_segments  # noqa: F401  (re-exported)


class MediaError(RuntimeError):
    pass


def ffmpeg(args: list[str], cwd: Path | None = None, *, quiet: bool = True) -> str:
    """Run ffmpeg; return stderr (where ffmpeg prints analysis output). Raises MediaError on failure."""
    cmd = [find_ffmpeg(), "-hide_banner", "-nostdin", "-y"]
    if quiet:
        cmd += ["-loglevel", "error"]
    r = subprocess.run(cmd + args, capture_output=True, text=True, cwd=cwd, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise MediaError(f"ffmpeg failed ({r.returncode}): {r.stderr.strip()[-1500:]}")
    return r.stderr


def _info(path: Path) -> str:
    r = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return r.stderr


def probe(path: Path) -> dict:
    """Codec, size, fps, pixel format, duration and audio presence, parsed from `ffmpeg -i`."""
    err = _info(path)
    dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", err)
    if not dur:
        raise MediaError(f"Not a readable media file: {Path(path).name}")
    h, m, s = dur.groups()
    out = {"duration_s": int(h) * 3600 + int(m) * 60 + float(s), "has_audio": bool(re.search(r"Stream #.*Audio:", err)),
           "has_video": False, "bytes": Path(path).stat().st_size}
    v = re.search(r"Stream #\S+.*?Video: (\w+)[^,]*, (\w+)[^,]*?(?:\([^)]*\))?, (\d{2,5})x(\d{2,5})", err)
    if v:
        out.update(has_video=True, video_codec=v.group(1), pix_fmt=v.group(2), width=int(v.group(3)),
                   height=int(v.group(4)))
        fps = re.search(r"(\d+(?:\.\d+)?) fps", err)
        out["fps"] = float(fps.group(1)) if fps else None
    a = re.search(r"Stream #.*Audio: (\w+)[^,]*, (\d+) Hz", err)
    if a:
        out.update(audio_codec=a.group(1), sample_rate=int(a.group(2)))
    return out


def silences(path: Path, noise_db: float = -35.0, min_s: float = 0.12) -> list[tuple[float, float]]:
    """Silent intervals (start, end) in seconds, using FFmpeg silencedetect."""
    err = ffmpeg(["-i", str(path), "-af", f"silencedetect=noise={noise_db}dB:d={min_s}", "-f", "null", "-"],
                 quiet=False)
    starts = [float(x) for x in re.findall(r"silence_start: (-?\d+(?:\.\d+)?)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: (-?\d+(?:\.\d+)?)", err)]
    return [(max(0.0, a), b) for a, b in zip(starts, ends) if b > a]


def loudness(path: Path) -> dict:
    """Integrated loudness (LUFS) and true peak (dBTP) from FFmpeg ebur128."""
    err = ffmpeg(["-i", str(path), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"], quiet=False)
    summary = err[err.rfind("Summary:"):] if "Summary:" in err else err
    i = re.search(r"I:\s*(-?\d+(?:\.\d+)?) LUFS", summary)
    tp = re.search(r"True peak:\s*Peak:\s*(-?\d+(?:\.\d+)?) dBFS", summary, re.S)
    return {"integrated_lufs": float(i.group(1)) if i else None, "true_peak_dbtp": float(tp.group(1)) if tp else None}


def loudnorm_measure(path: Path, target_i: float, target_tp: float, target_lra: float = 11.0) -> dict:
    err = ffmpeg(["-i", str(path), "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
                  "-f", "null", "-"], quiet=False)
    blob = err[err.rfind("{"): err.rfind("}") + 1]
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        raise MediaError("Could not read loudnorm measurement") from None
