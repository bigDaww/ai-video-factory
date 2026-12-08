"""Test doubles. Everything here fakes Modal: it proves our logic (budget, caching, interface),
NOT that the GPU containers or models work. Real validation needs a Modal account and the GPU run."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from PIL import Image

from avatar_gpu.media import find_ffmpeg


def _ff(*args: str) -> None:
    r = subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.fixture
def host_png(tmp_path) -> Path:
    p = tmp_path / "host.png"
    Image.new("RGB", (768, 768), (180, 140, 120)).save(p)
    return p


@pytest.fixture
def voice_mp3(tmp_path) -> Path:
    p = tmp_path / "voice.mp3"
    _ff("-f", "lavfi", "-i", "sine=frequency=220:duration=12", "-c:a", "libmp3lame", str(p))
    return p


@pytest.fixture
def voice_wav_short(tmp_path) -> Path:
    p = tmp_path / "short.wav"
    _ff("-f", "lavfi", "-i", "sine=frequency=330:duration=4", str(p))
    return p


@pytest.fixture
def sample_mp4(tmp_path) -> Path:
    p = tmp_path / "clip.mp4"
    _ff("-f", "lavfi", "-i", "testsrc=size=512x512:rate=25:duration=2", "-f", "lavfi", "-i", "sine=duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p))
    return p
