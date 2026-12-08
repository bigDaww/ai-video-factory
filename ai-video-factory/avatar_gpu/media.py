"""Local media preparation. Runs on your computer; no GPU, no Modal."""
from __future__ import annotations

import hashlib
import io
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from .provider import HostAsset

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}
MAX_PIXELS = 25_000_000


class MediaError(ValueError):
    pass


def find_ffmpeg() -> str:
    import os, shutil
    p = os.environ.get("FFMPEG_PATH")
    if p and Path(p).exists():
        return p
    w = shutil.which("ffmpeg")
    if w:
        return w
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise MediaError("FFmpeg not found. Install it, set FFMPEG_PATH, or `pip install imageio-ffmpeg`.") from None


def prepare_host(path: Path) -> HostAsset:
    path = Path(path)
    if path.suffix.lower() not in IMAGE_EXT:
        raise MediaError(f"Host image must be one of {sorted(IMAGE_EXT)}")
    try:
        im = Image.open(path)
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise MediaError(f"Cannot read host image: {type(e).__name__}") from None
    w, h = im.size
    if w * h > MAX_PIXELS:
        raise MediaError(f"Image too large ({w}x{h}); resize below {MAX_PIXELS // 1_000_000} megapixels")
    warns = []
    if min(w, h) < 512:
        warns.append(f"Image is {w}x{h}; FlashHead renders at 512x512 so a larger source is better.")
    if abs(w - h) > 0.05 * max(w, h):
        warns.append("Image is not square. FlashHead centre-crops to 512x512, so keep the face centred.")
    buf = io.BytesIO()
    im.save(buf, "PNG")
    data = buf.getvalue()
    return HostAsset(path=path, sha256=hashlib.sha256(data).hexdigest(), width=w, height=h,
                     png_bytes=data, warnings=tuple(warns))


def prepare_audio(path: Path, seconds: float, *, allow_short: bool = False) -> tuple[bytes, str, float]:
    """Return (16 kHz mono PCM16 WAV bytes, sha256, duration) trimmed to `seconds`."""
    path = Path(path)
    if path.suffix.lower() not in AUDIO_EXT:
        raise MediaError(f"Audio must be one of {sorted(AUDIO_EXT)}")
    src_dur = probe_duration(path)
    if src_dur < seconds - 0.05 and not allow_short:
        raise MediaError(f"Audio is {src_dur:.1f}s but {seconds:.0f}s were requested "
                         f"(use --allow-short to run on the shorter clip)")
    dur = min(seconds, src_dur)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "a.wav"
        r = subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
                            "-t", f"{dur:.3f}", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            raise MediaError(f"ffmpeg could not convert the audio: {r.stderr.strip()[-200:]}")
        data = out.read_bytes()
    return data, hashlib.sha256(data).hexdigest(), probe_duration_bytes(data)


VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
RATIO_16_9 = 9 / 16
REF_FPS = 25  # InfiniteTalk reads reference frames by index on a 25 fps timeline


def check_reference_video(path: Path, seconds: float, tolerance: float = 0.02) -> dict:
    """Probe a reference video and say whether it can drive a `seconds`-long clip. Raises MediaError if not."""
    path = Path(path)
    if path.suffix.lower() not in VIDEO_EXT:
        raise MediaError(f"Reference video must be one of {sorted(VIDEO_EXT)}")
    info = probe_video(path)
    ratio = info["height"] / info["width"]
    if abs(ratio - RATIO_16_9) > tolerance * RATIO_16_9:
        raise MediaError(f"{path.name} is {info['width']}x{info['height']}; a 16:9 landscape video is required")
    if info["duration_s"] < seconds + 0.2:
        raise MediaError(f"{path.name} is {info['duration_s']:.2f} s; it must be at least {seconds + 0.2:.1f} s "
                         f"for a {seconds:g} s voiceover")
    return info


def prepare_reference_video(path: Path, seconds: float, width: int | None, height: int | None,
                            anchor: str = "center", max_side: int | None = None) -> tuple[bytes, str, dict]:
    """Return (H.264 bytes, sha256, info): the reference at 25 fps, no audio, trimmed.

    width/height given: scale to cover and crop to exactly that size; `anchor` picks which part of the frame is
    kept ('center' or 'top'). width/height None: keep the source resolution (framing untouched), downscaling only
    if the long side exceeds `max_side`.
    """
    if anchor not in ("center", "top"):
        raise MediaError("anchor must be 'center' or 'top'")
    info = check_reference_video(path, seconds)
    if width is None:
        size = ""
        if max_side and info["width"] > max_side:
            size = f"scale={max_side}:-2:flags=lanczos,"
        vf = f"fps={REF_FPS},{size}setsar=1"
    else:
        y = "(ih-oh)/2" if anchor == "center" else "0"
        vf = (f"fps={REF_FPS},scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
              f"crop={width}:{height}:(iw-ow)/2:{y},setsar=1")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "ref.mp4"
        r = subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
                            "-t", f"{seconds + 0.5:.3f}", "-vf", vf, "-an", "-c:v", "libx264", "-preset", "medium",
                            "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            raise MediaError(f"ffmpeg could not prepare the reference video: {r.stderr.strip()[-200:]}")
        data = out.read_bytes()
        got = probe_video(out)
    return data, hashlib.sha256(data).hexdigest(), {
        "source": {k: info[k] for k in ("width", "height", "fps", "duration_s")},
        "prepared": {"width": got["width"], "height": got["height"], "fps": got["fps"],
                     "duration_s": got["duration_s"], "bytes": len(data), "anchor": anchor}}


def probe_duration(path: Path) -> float:
    r = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr)
    if not m:
        raise MediaError(f"Cannot read duration of {Path(path).name}")
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def probe_duration_bytes(wav: bytes) -> float:
    import wave
    with wave.open(io.BytesIO(wav), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def probe_video(path: Path) -> dict:
    r = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    err = r.stderr
    v = re.search(r"Stream #\d+:\d+.*?Video: (\w+).*?, (\d{2,5})x(\d{2,5})", err)
    fps = re.search(r"(\d+(?:\.\d+)?) fps", err)
    dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", err)
    if not v or not dur:
        raise MediaError("Output is not a readable video")
    h, m, s = dur.groups()
    return {"codec": v.group(1), "width": int(v.group(2)), "height": int(v.group(3)),
            "fps": float(fps.group(1)) if fps else None,
            "duration_s": int(h) * 3600 + int(m) * 60 + float(s),
            "has_audio": "Audio:" in err, "bytes": Path(path).stat().st_size}
