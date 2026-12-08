from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Protocol

import httpx

from .config import redact
from .models import LLMSettings


class LLMError(Exception):
    def __init__(self, message: str, *, fatal: bool = False, retryable: bool = False):
        super().__init__(message)
        self.fatal, self.retryable = fatal, retryable


class LLM(Protocol):
    name: str

    def generate(self, system: str, user: str) -> str: ...


_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


class OpenAICompatibleLLM:
    name = "openai_compatible"

    def __init__(self, cfg: LLMSettings, transport: httpx.BaseTransport | None = None):
        if not cfg.base_url or not cfg.model:
            raise LLMError("LLM base_url and model must be set for the openai_compatible provider", fatal=True)
        key = os.environ.get(cfg.api_key_env, "")
        if not key:
            raise LLMError(f"Environment variable {cfg.api_key_env} is not set (put it in .env)", fatal=True)
        self.cfg, self._key, self._transport = cfg, key, transport

    def generate(self, system: str, user: str) -> str:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        body = {"model": self.cfg.model, "temperature": self.cfg.temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        try:
            with httpx.Client(timeout=self.cfg.timeout_s, transport=self._transport) as c:
                r = c.post(url, json=body, headers={"Authorization": f"Bearer {self._key}"})
        except (httpx.TimeoutException, httpx.TransportError) as e:
            raise LLMError(f"LLM network error: {type(e).__name__}", retryable=True) from None
        if r.status_code in (401, 403):
            raise LLMError(f"LLM authentication failed (HTTP {r.status_code})", fatal=True)
        if r.status_code in (408, 429, 500, 502, 503, 504):
            raise LLMError(f"LLM temporary error (HTTP {r.status_code})", retryable=True)
        if r.status_code >= 400:
            raise LLMError(f"LLM request rejected (HTTP {r.status_code}): {redact(r.text[:300])}")
        try:
            return r.json()["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, ValueError):
            raise LLMError("Unexpected LLM response shape") from None


class KiroCLILLM:
    """Runs `kiro-cli chat --no-interactive` (see https://kiro.dev/docs/cli/headless/).

    Authentication comes from KIRO_API_KEY in the environment (or a stored `kiro-cli login`).
    No tools are trusted, so the agent can only answer in text. The prompt is passed on stdin.
    """

    name = "kiro_cli"

    def __init__(self, cfg: LLMSettings):
        self.cfg = cfg
        self.bin = shutil.which("kiro-cli")
        if not self.bin and os.name == "nt":
            for variable, suffix in (("ProgramFiles", "Kiro-Cli/kiro-cli.exe"),
                                     ("LOCALAPPDATA", "Kiro-Cli/kiro-cli.exe"),
                                     ("LOCALAPPDATA", "Programs/Kiro-Cli/kiro-cli.exe")):
                if os.environ.get(variable):
                    candidate = Path(os.environ[variable]) / suffix
                    if candidate.is_file():
                        self.bin = str(candidate)
                        break
        if not self.bin:
            raise LLMError("kiro-cli not found on PATH. Install Kiro CLI or choose another provider.", fatal=True)

    def generate(self, system: str, user: str) -> str:
        prompt = f"{system}\n\n---\n\n{user}"
        cmd = [self.bin, "chat", *self.cfg.kiro_args, "--no-interactive"]
        if self.cfg.model:
            cmd += ["--model", self.cfg.model]
        try:
            with tempfile.TemporaryDirectory(prefix="vf_kiro_") as cwd:
                r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=cwd,
                                   timeout=self.cfg.timeout_s, encoding="utf-8")
        except subprocess.TimeoutExpired:
            raise LLMError("kiro-cli timed out", retryable=True) from None
        out = _ANSI.sub("", r.stdout or "")
        err = _ANSI.sub("", r.stderr or "")
        if r.returncode != 0:
            low = (err + out).lower()
            if any(w in low for w in ("unauthor", "api key", "not logged in", "login", "credentials")):
                raise LLMError("kiro-cli authentication failed. Set KIRO_API_KEY.", fatal=True)
            raise LLMError(f"kiro-cli exited with code {r.returncode}: {redact(err.strip()[-300:])}",
                           retryable=True)
        return out


class ManualLLM:
    name = "manual"

    def generate(self, system: str, user: str) -> str:
        raise LLMError("This channel uses the manual provider. Import finished scripts instead.", fatal=False)


def make_llm(cfg: LLMSettings, transport: httpx.BaseTransport | None = None) -> LLM:
    if cfg.provider == "openai_compatible":
        return OpenAICompatibleLLM(cfg, transport)
    if cfg.provider == "kiro_cli":
        return KiroCLILLM(cfg)
    return ManualLLM()


START, END = "<<<SCRIPT>>>", "<<<END>>>"


def extract_script(raw: str) -> tuple[str, bool]:
    """Return (script, markers_found)."""
    raw = _ANSI.sub("", raw)
    m = re.search(re.escape(START) + r"\s*(.*?)\s*" + re.escape(END), raw, re.S)
    if m:
        return m.group(1).strip(), True
    return raw.strip(), False
