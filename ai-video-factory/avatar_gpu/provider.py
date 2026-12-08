"""Provider-neutral avatar interface (section 10 of the project brief).

The rest of the application depends only on this module. Modal is one implementation
(`modal_provider.ModalAvatarProvider`); a RunPod, notebook-bundle or commercial-API provider can be
added without touching callers.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class Availability:
    available: bool
    reason: str  # human readable; never claim "connected" without a real handshake
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Capabilities:
    """None means "not verified". True/False must come from a source or a benchmark."""
    model_key: str
    display_name: str
    required_vram_gb: float | None
    precision: str
    resolution: str
    max_tested_clip_s: float | None
    facial_animation: bool | None
    head_motion: bool | None
    upper_body_motion: bool | None
    hand_gestures: bool | None
    text_conditioning: bool | None
    audio_conditioning: bool | None
    driving_video: bool | None
    commercial_notes: str
    default_gpu: str
    verified: bool  # True only after a successful benchmark recorded in data/benchmarks
    notes: str = ""


@dataclass(frozen=True)
class CostEstimate:
    expected_usd: float | None  # None until a benchmark has measured this model
    worst_case_usd: float  # hard cap from timeouts; the budget guard reserves this
    basis: str
    gpu: str


@dataclass(frozen=True)
class HostAsset:
    path: Path
    sha256: str
    width: int
    height: int
    png_bytes: bytes = field(repr=False, default=b"")
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class GenerationRequest:
    model_key: str
    host: HostAsset
    audio_wav_16k: bytes = field(repr=False)
    audio_sha256: str
    audio_seconds: float
    seed: int = 42
    prompt: str | None = None  # only mapped if the model supports text conditioning
    options: dict[str, Any] = field(default_factory=dict)
    project_id: str = "adhoc"
    scene_id: str = "adhoc"
    # Prepared reference video (video-to-video). When set, host.sha256 is this video's hash and host.png_bytes is empty.
    cond_video: bytes = field(repr=False, default=b"")

    def cache_key(self, code_revision: str) -> str:
        import hashlib, json
        h = hashlib.sha256()
        h.update(json.dumps([self.model_key, self.host.sha256, self.audio_sha256, self.seed,
                             self.prompt, self.options, code_revision], sort_keys=True).encode())
        return h.hexdigest()[:24]


@dataclass(frozen=True)
class JobHandle:
    job_id: str  # provider call id (Modal FunctionCall id)
    ledger_id: str
    model_key: str
    cache_key: str
    submitted_at: float


@dataclass(frozen=True)
class JobStatus:
    state: Literal["pending", "running", "succeeded", "failed", "cancelled", "unknown"]
    detail: str = ""


@dataclass(frozen=True)
class AvatarClip:
    path: Path
    width: int
    height: int
    fps: float
    duration_s: float
    metrics: dict[str, Any]
    cache_hit: bool = False


class AvatarProvider(ABC):
    name: str

    @abstractmethod
    def check_availability(self) -> Availability: ...

    @abstractmethod
    def get_capabilities(self) -> Capabilities: ...

    @abstractmethod
    def estimate_cost(self, request: GenerationRequest) -> CostEstimate: ...

    @abstractmethod
    def prepare_host(self, image_path: Path) -> HostAsset: ...

    @abstractmethod
    def submit_generation(self, request: GenerationRequest) -> JobHandle: ...

    @abstractmethod
    def get_status(self, handle: JobHandle) -> JobStatus: ...

    @abstractmethod
    def download_result(self, handle: JobHandle, dest_dir: Path) -> AvatarClip: ...

    @abstractmethod
    def cancel_job(self, handle: JobHandle) -> None: ...
