from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path


class FFmpegError(RuntimeError):
    pass


def find_ffmpeg() -> str:
    p = os.environ.get("FFMPEG_PATH")
    if p and Path(p).exists():
        return p
    w = shutil.which("ffmpeg")
    if w:
        return w
    try:
        import imageio_ffmpeg  # optional: ships a static ffmpeg binary (pip install imageio-ffmpeg)

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise FFmpegError("FFmpeg not found. Install it, add it to PATH, set FFMPEG_PATH, "
                          "or run: pip install imageio-ffmpeg") from None


def run_ffmpeg(args: list[str], cwd: Path | None = None) -> None:
    r = subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args],
                       capture_output=True, text=True, cwd=cwd)
    if r.returncode != 0:
        raise FFmpegError(f"ffmpeg failed: {r.stderr.strip()[-500:]}")


def media_duration(path: Path) -> float:
    path = Path(path)
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as w:
                return w.getnframes() / float(w.getframerate())
        except (wave.Error, EOFError):
            pass
    r = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr)
    if not m:
        raise FFmpegError(f"Cannot read duration of {path.name}")
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def merge_segments(wavs: list[Path], out_wav: Path, out_mp3: Path, *, fade_ms: int = 15,
                   gap_ms: int = 150) -> float:
    """Join segment WAVs into voiceover.wav and voiceover.mp3 without clicks.

    Each segment gets a short fade in/out (removes edge clicks) and, except the last, a short silence
    pad so paragraph joins breathe. All segments are normalised to 44.1 kHz mono PCM16 and joined with
    the concat demuxer (no re-encoding at the join). Returns the merged duration in seconds.
    """
    if not wavs:
        raise ValueError("No segments to merge")
    out_wav, out_mp3 = Path(out_wav), Path(out_mp3)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    f = fade_ms / 1000.0
    with tempfile.TemporaryDirectory(prefix="vf_merge_") as td:
        tdir = Path(td)
        names = []
        for i, w in enumerate(wavs):
            dur = media_duration(w)
            ff = min(f, dur / 4)
            af = f"afade=t=in:st=0:d={ff:.4f},afade=t=out:st={max(dur - ff, 0):.4f}:d={ff:.4f}"
            if i < len(wavs) - 1 and gap_ms > 0:
                af += f",apad=pad_dur={gap_ms / 1000.0:.3f}"
            name = f"p{i:04d}.wav"
            run_ffmpeg(["-i", str(w), "-af", af, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", name], cwd=tdir)
            names.append(name)
        (tdir / "list.txt").write_text("".join(f"file '{n}'\n" for n in names), encoding="utf-8")
        tmp_wav = out_wav.with_name(out_wav.name + ".part")
        run_ffmpeg(["-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", "-f", "wav", str(tmp_wav)], cwd=tdir)
    os.replace(tmp_wav, out_wav)
    tmp_mp3 = out_mp3.with_name(out_mp3.name + ".part")
    run_ffmpeg(["-i", str(out_wav), "-codec:a", "libmp3lame", "-b:a", "128k", "-ar", "44100", "-f", "mp3", str(tmp_mp3)])
    os.replace(tmp_mp3, out_mp3)
    return media_duration(out_wav)
