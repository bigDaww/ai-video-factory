"""HeyGen text-to-speech client.

Only these endpoints are used (verified against developers.heygen.com on 2026-11-27):
  POST /v3/models/audio/tts          generate one completed WAV (free model only)
  GET  /v3/models/audio/voices       list voices (no generation, no credit use)
  GET  /v3/users/me                  verify the API key

Avatar, video, translation, lipsync and every other endpoint are deliberately not implemented.
Only the free model `heygen-voice-1-turbo-free` can be requested.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .config import FREE_MODEL
from .util import atomic_write_bytes

TTS_PATH = "/v3/models/audio/tts"
VOICES_PATH = "/v3/models/audio/voices"
ME_PATH = "/v3/users/me"

FATAL_STATUS = {401, 402, 403}
RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


class HeyGenError(Exception):
    """kind: 'fatal' stops the whole batch, 'retry' is transient, 'permanent' fails this item."""

    def __init__(self, message: str, *, kind: str = "permanent", status: int | None = None,
                 code: str | None = None, param: str | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.kind, self.status, self.code, self.param, self.retry_after = kind, status, code, param, retry_after


@dataclass
class SpeechResult:
    audio_url: str
    duration: float
    request_id: str | None
    language: str | None


def _parse_error(r: httpx.Response) -> tuple[str | None, str, str | None]:
    code = param = None
    msg = r.text[:300]
    try:
        err = r.json().get("error") or {}
        code, param = err.get("code"), err.get("param")
        msg = err.get("message") or msg
    except Exception:
        pass
    return code, msg, param


def _retry_after(r: httpx.Response) -> float | None:
    v = r.headers.get("Retry-After")
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


class HeyGenClient:
    def __init__(self, api_key: str, base_url: str = "https://api.heygen.com", *,
                 model: str = FREE_MODEL, transport: httpx.BaseTransport | None = None):
        if not api_key:
            raise HeyGenError("HEYGEN_API_KEY is not set (put it in .env)", kind="fatal")
        if model != FREE_MODEL:
            raise ValueError(f"Refusing model '{model}'. Only the free model '{FREE_MODEL}' is allowed.")
        self.model = model
        self._transport = transport
        self._client = httpx.Client(
            base_url=base_url,
            headers={"X-Api-Key": api_key, "Content-Type": "application/json"},
            timeout=httpx.Timeout(connect=15, read=300, write=60, pool=30),
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _request(self, method: str, path: str, **kw: Any) -> httpx.Response:
        try:
            r = self._client.request(method, path, **kw)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            raise HeyGenError(f"Network error: {type(e).__name__}", kind="retry") from None
        if r.status_code < 400:
            return r
        code, msg, param = _parse_error(r)
        if r.status_code in FATAL_STATUS:
            kind = "fatal"
        elif r.status_code in RETRY_STATUS:
            kind = "retry"
        else:
            kind = "permanent"
        raise HeyGenError(f"HTTP {r.status_code} {code or ''}: {msg}", kind=kind, status=r.status_code,
                          code=code, param=param, retry_after=_retry_after(r))

    def check_auth(self) -> dict:
        return self._request("GET", ME_PATH).json().get("data", {})

    def list_voices(self, *, public: bool = True, language: str | None = None, gender: str | None = None,
                    query: str | None = None, limit: int = 50, token: str | None = None) -> dict:
        params: dict[str, Any] = {"type": "public" if public else "private", "limit": limit}
        if language and public:
            params["language"] = language
        if gender and public:
            params["gender"] = gender
        if query and public:
            params["query"] = query
        if token:
            params["token"] = token
        return self._request("GET", VOICES_PATH, params=params).json()

    def synthesize(self, *, text: str, voice_id: str, language: str | None = None, seed: int | None = None,
                   expressiveness_boost: float | None = None, speed: float | None = None,
                   previous_request_ids: list[str] | None = None) -> SpeechResult:
        if not text.strip():
            raise HeyGenError("Empty text", kind="permanent")
        if len(text) > 10_000:
            raise HeyGenError("Text exceeds the documented 10,000 character limit", kind="permanent")
        body: dict[str, Any] = {"model": self.model, "voice_id": voice_id, "text": text}
        if language:
            body["language"] = language
        if seed is not None:
            body["seed"] = seed
        if expressiveness_boost is not None:
            body["expressiveness_boost"] = expressiveness_boost
        if speed is not None:
            body["speed"] = speed
        if previous_request_ids:
            body["previous_request_ids"] = previous_request_ids[-3:]
        r = self._request("POST", TTS_PATH, json=body)
        try:
            data = r.json()["data"]
            return SpeechResult(audio_url=data["audio_url"], duration=float(data["duration"]),
                                request_id=r.headers.get("X-Request-Id"),
                                language=r.headers.get("Content-Language"))
        except (KeyError, ValueError, TypeError):
            raise HeyGenError("Unexpected response shape from TTS endpoint", kind="retry") from None

    def download(self, url: str, dest: Path, attempts: int = 3) -> int:
        """Download generated audio. The API key is NOT sent to the audio host."""
        if not url.startswith("https://"):
            raise HeyGenError("Refusing non-HTTPS audio URL", kind="permanent")
        last: Exception | None = None
        for i in range(attempts):
            try:
                with httpx.Client(timeout=httpx.Timeout(connect=15, read=120, write=30, pool=30),
                                  transport=self._transport, follow_redirects=True) as c:
                    r = c.get(url)
                    r.raise_for_status()
                    if len(r.content) < 100:
                        raise ValueError("audio file suspiciously small")
                    atomic_write_bytes(dest, r.content)
                    return len(r.content)
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(min(2 ** i, 8))
        raise HeyGenError(f"Audio download failed: {type(last).__name__}", kind="retry")
