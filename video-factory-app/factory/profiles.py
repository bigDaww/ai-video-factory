"""Channel production profiles, stored as editable JSON in data/channels/<id>.json.

`script` is vf's own ChannelConfig (script instructions, reference scripts, audience, length, voice, research,
LLM provider), so script generation and narration behave exactly as in the voiceover factory.
Everything else describes how the video is produced.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from . import config  # noqa: F401
from .util import atomic_write_json
from vf.models import ChannelConfig, LLMSettings


class Host(BaseModel):
    id: str = "host"
    name: str = "Host"
    title: str = ""  # shown in the lower third under the name
    voice_id: str = ""  # overrides script.voice_id when set
    reference_images: list[str] = Field(default_factory=list)  # for avatar generation later
    reference_videos: list[str] = Field(default_factory=list)  # 16:9 driving/reference clips
    notes: str = ""


class CaptionStyle(BaseModel):
    enabled: bool = True
    burn_in: bool = True  # captions rendered into the video; an SRT is always exported
    font: str = "Arial"
    font_size: int = 58  # at 1080p; scaled for other heights
    max_chars_per_line: int = Field(38, ge=10, le=80)
    max_lines: int = Field(2, ge=1, le=3)
    max_cue_s: float = Field(4.0, ge=1.0, le=8.0)
    min_cue_s: float = Field(0.8, ge=0.2, le=3.0)
    text_color: str = "#FFFFFF"
    outline_color: str = "#000000"
    outline: float = 3.0
    margin_bottom: int = 70  # px at 1080p


class VisualStyle(BaseModel):
    font: str = "Arial"
    primary_color: str = "#FFFFFF"
    accent_color: str = "#FFC400"
    background_color: str = "#111820"
    image_style_prompt: str = ("photorealistic documentary B-roll, natural light, shallow depth of field, "
                               "16:9, no text, no logos, no watermarks")
    ken_burns: bool = True  # slow zoom on stills
    chapter_cards: bool = True
    lower_third: bool = True
    keyword_callouts: bool = True
    captions: CaptionStyle = Field(default_factory=CaptionStyle)


class SceneMix(BaseModel):
    talking_head_ratio: float = Field(0.30, ge=0.0, le=1.0)  # share of runtime on the host
    talking_head_max_clips: int | None = Field(default=None, ge=1)
    tolerance: float = Field(0.03, ge=0.0, le=0.2)
    talking_head_min_s: float = Field(6.0, ge=1.0)
    talking_head_max_s: float = Field(20.0, ge=2.0)
    broll_min_s: float = Field(4.0, ge=1.0)
    broll_max_s: float = Field(10.0, ge=2.0)
    hook_talking_head: bool = True  # the opening is on the host
    # Split of the non-host time between B-roll kinds (normalised).
    image_share: float = Field(0.60, ge=0)
    ai_video_share: float = Field(0.25, ge=0)
    graphic_share: float = Field(0.15, ge=0)

    @model_validator(mode="after")
    def _check(self) -> "SceneMix":
        if self.talking_head_min_s > self.talking_head_max_s or self.broll_min_s > self.broll_max_s:
            raise ValueError("min scene length must not exceed max scene length")
        if self.image_share + self.ai_video_share + self.graphic_share <= 0:
            raise ValueError("at least one B-roll share must be > 0")
        return self


class Providers(BaseModel):
    llm: Literal["channel", "mock"] = "channel"  # channel = script.llm (openai_compatible | kiro_cli | manual)
    tts: Literal["heygen", "existing", "mock"] = "heygen"  # existing = the project's inputs/voiceover.* file
    image: Literal["openai_images", "mock", "none"] = "mock"
    planner: Literal["heuristic", "llm"] = "heuristic"  # visual prompts per scene
    image_model: str = "gpt-image-1"
    image_base_url: str = "https://api.openai.com/v1"
    image_api_key_env: str = "IMAGE_API_KEY"
    image_size: str = "1536x1024"
    image_quality: str = ""  # passed through when set (e.g. "low", "medium", "high")
    image_cost_usd: float = Field(0.04, ge=0)  # your estimate per image; used for budget checks
    llm_cost_per_call_usd: float = Field(0.0, ge=0)  # your estimate; free CLIs and local models are 0


class AudioMix(BaseModel):
    music_path: str = ""  # a file you are licensed to use; looped under narration
    music_license: str = ""  # required when music_path is set (stored in the report)
    music_volume_db: float = -22.0
    duck: bool = True  # sidechain compression under speech
    loudness_lufs: float = -14.0
    true_peak_db: float = -1.0


class RenderSettings(BaseModel):
    width: int = 1920
    height: int = 1080
    fps: int = 30
    crf: int = Field(20, ge=0, le=51)
    preset: str = "veryfast"  # libx264 preset; slower = smaller files
    graphics_engine: Literal["auto", "hyperframes", "ffmpeg"] = "auto"
    audio_bitrate: str = "192k"


class Budget(BaseModel):
    max_usd_per_video: float = Field(2.0, ge=0)


class ChannelProfile(BaseModel):
    id: str
    name: str
    script: ChannelConfig
    hosts: list[Host] = Field(default_factory=lambda: [Host()])
    default_host: str = "host"
    video_library: str = ""
    style: VisualStyle = Field(default_factory=VisualStyle)
    mix: SceneMix = Field(default_factory=SceneMix)
    providers: Providers = Field(default_factory=Providers)
    audio: AudioMix = Field(default_factory=AudioMix)
    render: RenderSettings = Field(default_factory=RenderSettings)
    budget: Budget = Field(default_factory=Budget)

    @model_validator(mode="after")
    def _check(self) -> "ChannelProfile":
        if self.script.id != self.id:
            raise ValueError("script.id must equal the profile id")
        if self.script.video_minutes * 60 < 30:
            raise ValueError("target duration must be at least 30 seconds")
        if self.providers.tts == "heygen" and not self.voice_id:
            raise ValueError("a voice id is required when tts is 'heygen' (script.voice_id or the host's voice_id)")
        if self.providers.llm == "channel" and self.script.llm.provider != "manual" and not self.script.instructions.strip():
            raise ValueError("script.instructions (master script instructions) are required for LLM generation")
        if self.audio.music_path and not self.audio.music_license.strip():
            raise ValueError("audio.music_license is required when audio.music_path is set")
        if self.default_host not in {h.id for h in self.hosts}:
            raise ValueError(f"default_host '{self.default_host}' is not in hosts")
        return self

    @property
    def host(self) -> Host:
        return next(h for h in self.hosts if h.id == self.default_host)

    @property
    def voice_id(self) -> str:
        return next((h.voice_id for h in self.hosts if h.id == self.default_host and h.voice_id), self.script.voice_id)


def profile_path(channels_dir: Path, channel_id: str) -> Path:
    return Path(channels_dir) / f"{channel_id}.json"


def load_profile(channels_dir: Path, channel_id: str) -> ChannelProfile:
    p = profile_path(channels_dir, channel_id)
    if not p.exists():
        raise KeyError(f"No channel profile '{channel_id}' ({p})")
    return ChannelProfile.model_validate(json.loads(p.read_text(encoding="utf-8")))


def save_profile(channels_dir: Path, profile: ChannelProfile) -> Path:
    p = profile_path(channels_dir, profile.id)
    atomic_write_json(p, json.loads(profile.model_dump_json()))
    return p


def list_profiles(channels_dir: Path) -> list[str]:
    return sorted(p.stem for p in Path(channels_dir).glob("*.json"))


def new_profile(channel_id: str, name: str, *, instructions: str = "", voice_id: str = "", minutes: float = 10,
                wpm: int = 150, llm: str = "channel", tts: str = "heygen", image: str = "mock",
                host_name: str = "Host", talking_head_ratio: float = 0.30) -> ChannelProfile:
    script = ChannelConfig(id=channel_id, name=name, instructions=instructions, voice_id=voice_id,
                           video_minutes=minutes, words_per_minute=wpm, llm=LLMSettings())
    return ChannelProfile(id=channel_id, name=name, script=script, hosts=[Host(name=host_name)],
                          mix=SceneMix(talking_head_ratio=talking_head_ratio),
                          providers=Providers(llm=llm, tts=tts, image=image))
