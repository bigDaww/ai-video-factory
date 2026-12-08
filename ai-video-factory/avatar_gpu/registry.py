"""Model registry: what each model is, where it runs, and what we know about it.

Entries start with verified=False. A model becomes verified only when a benchmark report exists in
data/benchmarks. Values that are not documented by the model authors are None ("not verified"),
never guessed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .provider import Capabilities

FH_REPO = "https://github.com/Soul-AILab/SoulX-FlashHead.git"
FH_COMMIT = "5451c48f05d6b990d9acaf25435daaca51e03f7b"  # inspected 2026-11-27
IT_REPO = "https://github.com/MeiGen-AI/InfiniteTalk.git"
IT_COMMIT = "50aa0a94184315407a991ae804d9b58d6d311ba8"  # inspected 2026-11-27
CODE_REVISION = f"fh:{FH_COMMIT[:10]}+it:{IT_COMMIT[:10]}"  # unchanged so existing cache keys stay valid
MT_REPO = "https://github.com/TMElyralab/MuseTalk.git"
MT_COMMIT = "2536eaf06b85f775d8e04b7fd81bf6699155a58d"  # inspected 2026-11-27 (adds NOTICE with the HDTF statement)

# Models whose paid commands (GPU runs and weight downloads) are switched off. Plans and dry runs still work.
PAUSED: dict[str, str] = {
    "infinitetalk-fast": "paused by the user on 2026-11-27 in favour of MuseTalk 1.5",
    "infinitetalk-standard": "paused by the user on 2026-11-27 in favour of MuseTalk 1.5",
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    cls_name: str  # Modal class in modal_app.py
    default_gpu: str
    budget_group: str
    startup_timeout_s: int
    run_timeout_s: int
    cpu_cores: float
    mem_mib: int
    weights_volume: str
    weights_key: str  # argument for the download function
    profile: str = ""


MODELS: dict[str, ModelSpec] = {
    "flashhead-lite": ModelSpec("flashhead-lite", "FlashHeadLite", "L4", "lite",
                                startup_timeout_s=420, run_timeout_s=300, cpu_cores=2, mem_mib=12288,
                                weights_volume="avatar-weights-flashhead", weights_key="lite"),
    "flashhead-pro": ModelSpec("flashhead-pro", "FlashHeadPro", "L4", "pro_infinitetalk",
                               startup_timeout_s=420, run_timeout_s=600, cpu_cores=2, mem_mib=12288,
                               weights_volume="avatar-weights-flashhead", weights_key="pro"),
    # Profile 'fusionx_fast' mirrors the community Modal deployment of InfiniteTalk (8 steps, TeaCache).
    # Profile 'standard' uses the repository defaults (40 steps).
    # InfiniteTalk classes have no @modal.enter: weights load inside generate(), so startup_timeout only covers container
    # boot and the run timeout covers loading + generation. run_timeout_s here is the 480 default; see IT_RUN_TIMEOUT_S.
    "infinitetalk-fast": ModelSpec("infinitetalk-fast", "InfiniteTalkFast", "L40S", "pro_infinitetalk",
                                   startup_timeout_s=300, run_timeout_s=1800, cpu_cores=4, mem_mib=49152,
                                   weights_volume="avatar-weights-infinitetalk", weights_key="infinitetalk",
                                   profile="fusionx_fast"),
    "infinitetalk-standard": ModelSpec("infinitetalk-standard", "InfiniteTalkStandard", "A100-80GB",
                                       "pro_infinitetalk", startup_timeout_s=300, run_timeout_s=7200,
                                       cpu_cores=4, mem_mib=49152,
                                       weights_volume="avatar-weights-infinitetalk",
                                       weights_key="infinitetalk", profile="standard"),
    # MuseTalk 1.5: single-step latent inpainting of a 256x256 face crop, pasted back into every source frame.
    # No @modal.enter (the repo loads DWPose/S3FD at import and the rest inside main()), so the run timeout covers
    # loading + landmarks + inference + blending + encoding. 900 s is an unmeasured estimate for a 10 s 1080p clip.
    "musetalk-v15": ModelSpec("musetalk-v15", "MuseTalkV15", "L4", "musetalk",
                              startup_timeout_s=300, run_timeout_s=900, cpu_cores=4, mem_mib=16384,
                              weights_volume="avatar-weights-musetalk", weights_key="musetalk"),
}

# InfiniteTalk output sizes for a 16:9 reference (pinned repo: wan/utils/multitalk_utils.py ASPECT_RATIO_627 / _960).
# The repo picks the bucket nearest the input's height/width ratio (0.5625) and resize-and-centre-crops to it.
#   480: bucket 0.50 -> 896x448 (a 16:9 frame loses ~11% of its height)    720: bucket 0.55 -> 1280x704 (loses 16 px)
# Both use the same Wan2.1-I2V-14B-480P checkpoint (README "Run with 720P"); no extra weights.
IT_RESOLUTIONS = {
    "480": {"size": "infinitetalk-480", "width": 896, "height": 448},
    "720": {"size": "infinitetalk-720", "width": 1280, "height": 704},
}
# Hard run timeouts (seconds) for a 10 s clip = 4 chunks of 81 frames, including ~3-5 min of weight loading.
# ESTIMATES from compute arithmetic, not measurements; they set the worst-case cost the ledger reserves.
# Replace them with measured values after the first real run.
IT_RUN_TIMEOUT_S = {
    ("infinitetalk-fast", "480"): 1800, ("infinitetalk-fast", "720"): 3300,
    ("infinitetalk-standard", "480"): 7200, ("infinitetalk-standard", "720"): 14400,
}
WEIGHTS_GB = {  # download size into the Modal Volume (Hugging Face file sizes, checked 2026-11-27)
    "lite": 8.16,
    "pro": None,  # not checked
    "infinitetalk": 93.3,  # Wan2.1-I2V-14B-480P 82.23 + InfiniteTalk single 9.95 + FusionX I2V LoRA 0.37 + wav2vec2 ~0.76
    "musetalk": 4.4,  # musetalkV15/unet.pth 3.40 (checked) + sd-vae, whisper-tiny, DWPose, face-parse, resnet18 (~1.0, approx.)
}
MUSETALK_MAX_SIDE = 1920  # references larger than 1920x1080 are downscaled; smaller ones keep their resolution


def run_timeout_for(model_key: str, resolution: str | None) -> int:
    if resolution is None:
        return MODELS[model_key].run_timeout_s
    return IT_RUN_TIMEOUT_S[(model_key, resolution)]


CAPABILITIES: dict[str, Capabilities] = {
    "flashhead-lite": Capabilities(
        "flashhead-lite", "SoulX-FlashHead Lite (1.3B)", required_vram_gb=None, precision="bf16 (hard-coded in repo)",
        resolution="512x512 @ 25 fps", max_tested_clip_s=None, facial_animation=True, head_motion=None,
        upper_body_motion=False, hand_gestures=False, text_conditioning=False, audio_conditioning=True,
        driving_video=False,
        commercial_notes="DiT weights Apache-2.0; Lite uses the LTX VAE under Open-RAIL-M, whose use "
                         "restrictions apply to Lite. Read the Open-RAIL-M terms before monetising.",
        default_gpu="L4", verified=False,
        notes="Portrait only (no body or hands). Official speed figures are for an RTX 4090 with torch.compile and FP8; "
              "this benchmark runs eager mode first."),
    "flashhead-pro": Capabilities(
        "flashhead-pro", "SoulX-FlashHead Pro (1.3B)", required_vram_gb=None, precision="bf16 (hard-coded in repo)",
        resolution="512x512 @ 25 fps", max_tested_clip_s=None, facial_animation=True, head_motion=None,
        upper_body_motion=False, hand_gestures=False, text_conditioning=False, audio_conditioning=True,
        driving_video=False,
        commercial_notes="Pro uses the Wan 2.1 VAE; per the model card the whole Pro workflow is Apache-2.0.",
        default_gpu="L4", verified=False, notes="Roughly 4-6x Lite's cost per the community template (unmeasured here)."),
    "infinitetalk-fast": Capabilities(
        "infinitetalk-fast", "InfiniteTalk 14B (FusionX LoRA, 8 steps)", required_vram_gb=None,
        precision="bf16 with partial CPU offload",
        resolution="16:9 video in: 896x448 (480) or 1280x704 (720) @ 25 fps",
        max_tested_clip_s=None, facial_animation=True, head_motion=True, upper_body_motion=True,
        hand_gestures=None, text_conditioning=True, audio_conditioning=True, driving_video=True,
        commercial_notes="InfiniteTalk, Wan 2.1 and the FusionX LoRA are listed as Apache-2.0 on Hugging Face. "
                         "The InfiniteTalk README warns the FusionX LoRA can weaken identity and shift colour over long clips.",
        default_gpu="L40S", verified=False,
        notes="Hand gestures are not claimed by the authors; the README only mentions fewer hand/body distortions."),
    "infinitetalk-standard": Capabilities(
        "infinitetalk-standard", "InfiniteTalk 14B (repository defaults, 40 steps)", required_vram_gb=None,
        precision="bf16", resolution="16:9 video in: 896x448 (480) or 1280x704 (720) @ 25 fps", max_tested_clip_s=None,
        facial_animation=True, head_motion=True, upper_body_motion=True, hand_gestures=None,
        text_conditioning=True, audio_conditioning=True, driving_video=True,
        commercial_notes="Apache-2.0 per Hugging Face metadata for InfiniteTalk and Wan 2.1.",
        default_gpu="A100-80GB", verified=False,
        notes="Expected to be far slower and costlier than the fast profile. Not run unless explicitly requested."),
    "musetalk-v15": Capabilities(
        "musetalk-v15", "MuseTalk 1.5 (video dubbing)", required_vram_gb=None, precision="fp16 (--use_float16)",
        resolution="same as the reference video (face regenerated at 256x256 and pasted back)",
        max_tested_clip_s=None, facial_animation=True, head_motion=False, upper_body_motion=False,
        hand_gestures=False, text_conditioning=False, audio_conditioning=True, driving_video=True,
        commercial_notes="Code MIT; MuseTalk 1.5 weights MIT, but NOTICE (commit 2536eaf) says they were trained on "
                         "HDTF plus a private dataset and asks users to contact the HDTF owner about commercialization. "
                         "Dependencies per NOTICE: sd-vae-ft-mse, whisper, face-parsing MIT; DWPose Apache-2.0; "
                         "face-alignment BSD-3; S3FD listed without a licence.",
        default_gpu="L4", verified=False,
        notes="Head, body and hands come unchanged from the reference video (False above = not generated). "
              "Only the lower face is replaced. The host's face must be detectable in every frame."),
}


def benchmark_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "benchmarks"


def is_verified(data_dir: Path, key: str) -> bool:
    d = benchmark_dir(data_dir)
    if not d.exists():
        return False
    for p in d.glob(f"{key}_*.json"):
        try:
            if json.loads(p.read_text()).get("status") == "ok":
                return True
        except Exception:
            continue
    return False


def capabilities(data_dir: Path, key: str) -> Capabilities:
    from dataclasses import replace
    base = CAPABILITIES[key]
    return replace(base, verified=is_verified(data_dir, key))
