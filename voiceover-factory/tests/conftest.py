"""Test doubles. Everything here is a MOCK of HeyGen/LLM HTTP. None of it proves real API behaviour.

Real-API verification is a separate manual step: `python -m vf speak ...` with a real key.
"""
from __future__ import annotations

import io
import json
import math
import struct
import wave
from pathlib import Path

import httpx
import pytest

from vf import db as dbm
from vf.config import Settings
from vf.models import ChannelConfig
from vf.pipeline import Ctx

SECRET = "hg_test_SECRET_KEY_1234567890"


def make_wav(seconds: float = 1.0, freq: float = 440.0, rate: int = 44100) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * freq * i / rate)))
                          for i in range(int(seconds * rate)))
        w.writeframes(frames)
    return buf.getvalue()


class FakeHeyGen:
    """Mock HeyGen server. Records every request so tests can assert on calls."""

    def __init__(self):
        self.tts_calls: list[dict] = []
        self.downloads: list[str] = []
        self.auth_headers: list[str | None] = []
        self.fail_plan: dict[int, tuple[int, dict, dict]] = {}  # call number -> (status, json, headers)
        self.reject_param: str | None = None
        self.seconds_per_call = 1.0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        if url.host == "api.heygen.com":
            self.auth_headers.append(request.headers.get("x-api-key"))
            if url.path == "/v3/models/audio/tts":
                body = json.loads(request.content)
                self.tts_calls.append(body)
                n = len(self.tts_calls)
                if n in self.fail_plan:
                    st, js, hd = self.fail_plan[n]
                    return httpx.Response(st, json=js, headers=hd)
                if self.reject_param and self.reject_param in body:
                    return httpx.Response(400, json={"error": {"code": "invalid_parameter",
                                                               "message": "bad", "param": self.reject_param}})
                return httpx.Response(200, headers={"X-Request-Id": f"req_{n}", "Content-Language": "en"},
                                      json={"data": {"audio_url": f"https://audio.mock.invalid/{n}.wav",
                                                     "duration": self.seconds_per_call}})
            if url.path == "/v3/users/me":
                return httpx.Response(200, json={"data": {"email": "x@example.com"}})
            if url.path == "/v3/models/audio/voices":
                return httpx.Response(200, json={"data": [{"voice_id": "v1", "name": "Nadine"}], "has_more": False})
        if url.host == "audio.mock.invalid":
            self.downloads.append(str(url))
            assert "x-api-key" not in request.headers, "API key must not be sent to the audio host"
            return httpx.Response(200, content=make_wav(self.seconds_per_call))
        return httpx.Response(404)


@pytest.fixture
def fake():
    return FakeHeyGen()


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("HEYGEN_API_KEY", SECRET)
    monkeypatch.setenv("VF_PROMO_DEADLINE", "2099-01-01T00:00:00+00:00")
    s = Settings.load(root=tmp_path, data_dir=tmp_path / "data")
    s.max_attempts = 3
    return s


@pytest.fixture
def ctx(settings, fake):
    c = Ctx(settings, dbm.DB(settings.db_path), transport=httpx.MockTransport(fake), rpm=30,
            sleep=lambda s: None, echo=False)
    c.limiter.interval = 0
    return c


@pytest.fixture
def channel(ctx, tmp_path):
    cfg = ChannelConfig(id="home", name="Home", instructions="Write like a friendly neighbour. Short sentences.",
                        voice_id="83548de556df48ba8c09c42a57c51d85", language="en",
                        output_dir=str(tmp_path / "out"), max_chars=500)
    ctx.db.save_channel(cfg)
    return cfg


def long_script(paragraphs: int = 6, tag: str = "a") -> str:
    """Deterministic pseudo-text. Different tags share almost no 5-word phrases."""
    import random

    rnd = random.Random(tag)
    vocab = [f"{tag}{n}" for n in range(900)]
    return "\n\n".join(
        " ".join(rnd.choice(vocab) for _ in range(70)).capitalize() + "." for _ in range(paragraphs))


@pytest.fixture
def script_text():
    return long_script()
