"""Replaceable providers. Mock providers are test fixtures: their outputs are labelled `fixture: true`
and the production report records `fixture_used: true` for any project that used them."""
from __future__ import annotations

import base64
import hashlib
import os
import random
import re
import time
from pathlib import Path

import httpx

from . import config  # noqa: F401
from .graphics_draw import mock_image
from .util import FatalError, backoff_delay
from vf.llm import END, START, LLMError, make_llm as vf_make_llm


# ---------------------------------------------------------------------------------------------- LLM
class MockLLM:
    """Deterministic script writer for tests. Honours the requested word count and section format."""
    name = "mock"
    fixture = True

    def generate(self, system: str, user: str) -> str:
        topic = (re.search(r"Topic:\s*(.+)", user) or [None, "the topic"])[1].strip()
        m = re.search(r"about (\d+) spoken words", user)
        target = int(m.group(1)) if m else 300
        rng = random.Random(hashlib.sha256(topic.encode()).hexdigest())
        titles = ["Why this matters", "The first mistake", "What the numbers say", "A safer habit",
                  "Common myths", "What to check at home", "The expensive version", "Quick fixes",
                  "When to call a professional", "Wrapping up"]
        n_sections = max(3, min(len(titles), target // 120))
        chosen = [titles[0]] + titles[1:n_sections - 1] + [titles[-1]]
        per = max(40, target // len(chosen))
        fillers = [
            f"Most people never think about {topic.lower()} until something goes wrong.",
            "Here is the part that surprises almost everyone.",
            "In one survey, 3 out of 10 homes had at least one problem like this.",
            "The fix is usually simple, cheap and takes less than 5 minutes.",
            "Think of it as a small habit that quietly protects you every day.",
            "That is why the details matter more than the headline.",
            "If you remember only one thing, remember this rule.",
            "Let us look at what actually happens, step by step.",
            "It sounds minor, but small mistakes add up over a year.",
            "So, before you move on, take a quick look around your own home.",
        ]
        out = []
        for t in chosen:
            words, sents = 0, []
            while words < per:
                s = rng.choice(fillers)
                sents.append(s)
                words += len(s.split())
            half = len(sents) // 2 or 1
            out.append(f"## {t}\n{' '.join(sents[:half])}\n\n{' '.join(sents[half:])}".rstrip())
        return f"{START}\n" + "\n\n".join(out) + f"\n{END}"


def make_llm(profile):
    """Mock, or vf's own provider for the channel (openai_compatible | kiro_cli | manual)."""
    if profile.providers.llm == "mock":
        return MockLLM()
    try:
        return vf_make_llm(profile.script.llm)
    except LLMError as e:
        raise FatalError(str(e)) from None


def llm_call(llm, system: str, user: str, attempts: int = 4, sleep=time.sleep) -> str:
    n = 0
    while True:
        n += 1
        try:
            return llm.generate(system, user)
        except LLMError as e:
            if e.fatal:
                raise FatalError(str(e)) from None
            if not e.retryable or n >= attempts:
                raise
            sleep(backoff_delay(n))


# ---------------------------------------------------------------------------------------------- images
class ImageError(RuntimeError):
    pass


class MockImageProvider:
    name = "mock"
    fixture = True
    cost_usd = 0.0

    def generate(self, prompt: str, out_path: Path, width: int, height: int) -> dict:
        mock_image(prompt, out_path, width, height)
        return {"provider": self.name, "fixture": True, "model": "pillow-mock"}


class OpenAIImagesProvider:
    """OpenAI-compatible POST {base_url}/images/generations. Works with any service exposing that API."""
    name = "openai_images"
    fixture = False

    def __init__(self, p, transport: httpx.BaseTransport | None = None, sleep=time.sleep):
        self.p, self.transport, self.sleep = p, transport, sleep
        self.cost_usd = p.image_cost_usd
        key = os.environ.get(p.image_api_key_env, "")
        if not key:
            raise FatalError(f"Image provider needs the env var {p.image_api_key_env} (put it in video-factory-app/.env)")
        self._key = key

    def generate(self, prompt: str, out_path: Path, width: int, height: int) -> dict:
        body = {"model": self.p.image_model, "prompt": prompt[:3800], "size": self.p.image_size, "n": 1}
        if self.p.image_quality:
            body["quality"] = self.p.image_quality
        url = self.p.image_base_url.rstrip("/") + "/images/generations"
        for attempt in range(1, 5):
            try:
                with httpx.Client(transport=self.transport, timeout=httpx.Timeout(180, connect=15)) as c:
                    r = c.post(url, json=body, headers={"Authorization": f"Bearer {self._key}"})
                if r.status_code in (401, 403):
                    raise FatalError(f"Image API rejected the key ({r.status_code})")
                if r.status_code in (408, 429, 500, 502, 503, 504):
                    raise ImageError(f"retryable {r.status_code}")
                if r.status_code >= 400:
                    raise ValueError(f"Image API error {r.status_code}: {r.text[:300]}")
                item = r.json()["data"][0]
                if item.get("b64_json"):
                    data = base64.b64decode(item["b64_json"])
                elif item.get("url"):
                    with httpx.Client(transport=self.transport, timeout=120) as c:
                        data = c.get(item["url"]).raise_for_status().content
                else:
                    raise ValueError("Image API returned no image")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = out_path.with_name(out_path.name + ".part")
                tmp.write_bytes(data)
                os.replace(tmp, out_path)
                return {"provider": self.name, "fixture": False, "model": self.p.image_model,
                        "revised_prompt": item.get("revised_prompt")}
            except (ImageError, httpx.TransportError) as e:
                if attempt == 4:
                    raise ImageError(f"Image generation failed after {attempt} attempts: {e}") from None
                self.sleep(backoff_delay(attempt))
        raise ImageError("unreachable")


def make_image_provider(profile, transport: httpx.BaseTransport | None = None):
    kind = profile.providers.image
    if kind == "mock":
        return MockImageProvider()
    if kind == "openai_images":
        return OpenAIImagesProvider(profile.providers, transport)
    return None  # "none": image scenes stay as labelled placeholders
