from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ReferenceScript(BaseModel):
    name: str
    text: str


class ResearchSettings(BaseModel):
    # none   : no research
    # notes  : use the pasted notes below as the only research material
    # search : query the Brave Search API (needs BRAVE_API_KEY), fetch excerpts
    mode: Literal["none", "notes", "search"] = "none"
    max_sources: int = Field(5, ge=1, le=15)
    query_template: str = "{topic}"
    notes: str = ""


class LLMSettings(BaseModel):
    # openai_compatible : any /chat/completions endpoint (key read from env var `api_key_env`)
    # kiro_cli          : `kiro-cli chat --no-interactive` (KIRO_API_KEY in env)
    # manual            : no generation; import finished scripts instead
    provider: Literal["openai_compatible", "kiro_cli", "manual"] = "manual"
    model: str = ""
    base_url: str = ""
    api_key_env: str = "LLM_API_KEY"
    temperature: float = Field(0.8, ge=0, le=2)
    timeout_s: int = 600
    kiro_args: list[str] = Field(default_factory=lambda: ["--v3"])


class ChannelConfig(BaseModel):
    id: str
    name: str
    instructions: str = ""  # master script instructions, used verbatim
    reference_scripts: list[ReferenceScript] = Field(default_factory=list)
    audience: str = ""
    language: str = "en"  # HeyGen takes a lowercase base code such as "en"
    video_minutes: float = Field(10, gt=0, le=240)
    words_per_minute: int = Field(150, ge=60, le=260)
    voice_id: str = ""
    research: ResearchSettings = Field(default_factory=ResearchSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    output_dir: str = ""
    # Optional HeyGen controls. Left unset unless you choose a value.
    expressiveness_boost: float | None = Field(None, ge=0, le=1)
    speed: float | None = Field(None, ge=0.75, le=1.25)
    consistent_seed: bool = True
    strip_bracketed: bool = True  # remove [..] so it is not spoken or read as an audio tag
    max_chars: int | None = Field(None, ge=500, le=10_000)

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,40}", v):
            raise ValueError("id must be lowercase letters, digits, '-' or '_' (max 41 chars)")
        return v

    @field_validator("language")
    @classmethod
    def _lang(cls, v: str) -> str:
        v = v.strip().lower().split("-")[0].split("_")[0]  # "en-US" -> "en"
        if not re.fullmatch(r"[a-z]{2,3}", v):
            raise ValueError("language must be an ISO 639-1 code such as 'en'")
        return v

    @property
    def target_words(self) -> int:
        return int(self.video_minutes * self.words_per_minute)
