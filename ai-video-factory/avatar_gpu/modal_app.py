"""Modal app: images, weight volumes, weight downloaders and GPU classes.

Cost controls built into every GPU class (see also budget.py):
  * no always-on capacity: min_containers is left at its default of 0
  * max_containers=1, single_use_containers=True, scaledown_window=2 s
  * retries=0 (Modal never re-runs a failed call on its own)
  * hard `startup_timeout` and `timeout`, taken from registry.MODELS, so a call cannot bill past its cap

Run ephemerally from Python (see modal_provider.py); nothing here deploys itself.
"""
from __future__ import annotations

import time
from pathlib import Path

import modal

T_IMPORT = time.time()  # container uptime is measured from here (module import happens at container start)

from avatar_gpu.registry import FH_COMMIT, FH_REPO, IT_COMMIT, IT_REPO, MODELS, MT_COMMIT, MT_REPO  # noqa: E402

APP_NAME = "avatar-factory"
HERE = Path(__file__).resolve().parent
FH_DIR, IT_DIR = "/opt/flashhead", "/opt/infinitetalk"
FLASH_ATTN_WHEEL = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/"
                    "flash_attn-2.7.4.post1+cu12torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl")
# Prebuilt wheel for Python 3.11 (checked: HTTP 200). Avoids compiling flash-attn from source.


def _freeze(name: str) -> list[str]:
    """Exact dependency pins captured from environments where the repos' import chains were verified.

    Returns [] inside containers where non-Python files are not copied; image definitions are only
    needed on the machine that builds the image.
    """
    p = HERE / "images" / name
    if not p.exists():
        return []
    return [ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


app = modal.App(APP_NAME)
vol_flashhead = modal.Volume.from_name("avatar-weights-flashhead", create_if_missing=True)
vol_infinitetalk = modal.Volume.from_name("avatar-weights-infinitetalk", create_if_missing=True)

# Every image ends with add_local_python_source: Modal forbids build steps after add_local_* (unless copy=True),
# so variants derive from the base *before* local source is attached.
_hf_base = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub==0.36.2", "hf_transfer==0.1.9")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
hf_image = _hf_base.add_local_python_source("avatar_gpu")
mt_download_image = _hf_base.pip_install("gdown==5.2.0").add_local_python_source("avatar_gpu")

flashhead_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(*_freeze("flashhead.freeze.txt"), extra_options="--no-deps")
    .run_commands(f"git clone {FH_REPO} {FH_DIR} && git -C {FH_DIR} checkout {FH_COMMIT}")
    .env({"TOKENIZERS_PARALLELISM": "false", "MPLCONFIGDIR": "/tmp/mpl"})
    .add_local_python_source("avatar_gpu")
)

# InfiniteTalk pins torch 2.4.1 + xformers 0.0.28 + flash-attn 2.7.4.post1 (its README). The dependency snapshot
# was verified under Python 3.11 (same as the community Modal deployment), which needs the `ArgSpec` import in
# wan/multitalk.py commented out (removed from Python 3.11); the sed below does that.
infinitetalk_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "libsndfile1")
    .pip_install("torch==2.4.1", "torchvision==0.19.1", "torchaudio==2.4.1",
                 index_url="https://download.pytorch.org/whl/cu121")
    .pip_install("xformers==0.0.28.post1", extra_options="--no-deps")
    .pip_install(FLASH_ATTN_WHEEL, extra_options="--no-deps")
    .pip_install(*_freeze("infinitetalk.freeze.txt"), extra_options="--no-deps")
    .run_commands(
        f"git clone {IT_REPO} {IT_DIR} && git -C {IT_DIR} checkout {IT_COMMIT}",
        f"sed -i 's/^from inspect import ArgSpec/# from inspect import ArgSpec/' {IT_DIR}/wan/multitalk.py",
    )
    .env({"TOKENIZERS_PARALLELISM": "false", "MPLCONFIGDIR": "/tmp/mpl"})
    .add_local_python_source("avatar_gpu")
)


# MuseTalk 1.5, following its README: Python 3.10, torch 2.0.1 (cu118), mmcv 2.0.1, mmdet 3.1.0, mmpose 1.1.0, and
# requirements.txt minus tensorflow/tensorboard/gradio (training and demo only). mmpose is installed --no-deps to avoid
# building chumpy (only needed for SMPL); its runtime deps are listed explicitly. NOT import-tested: the first build
# and run verify it. The repo reads weights from ./models, which is linked to the volume mount.
MT_DIR = "/opt/musetalk"
MMCV_INDEX = "https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html"  # has mmcv-2.0.1-cp310 (checked)
S3FD_URL = "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth"  # fetched by the repo at first use
musetalk_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential", "curl")
    .pip_install("torch==2.0.1", "torchvision==0.15.2", "torchaudio==2.0.2",
                 index_url="https://download.pytorch.org/whl/cu118")
    .pip_install("diffusers==0.30.2", "accelerate==0.28.0", "numpy==1.23.5", "opencv-python==4.9.0.80",
                 "soundfile==0.12.1", "transformers==4.39.2", "huggingface_hub==0.30.2", "librosa==0.11.0",
                 "einops==0.8.1", "omegaconf==2.3.0", "ffmpeg-python==0.2.0", "moviepy==1.0.3",
                 "imageio[ffmpeg]==2.34.2", "requests", "gdown==5.2.0")
    .pip_install("mmengine==0.10.3", "openmim==0.3.9")
    .pip_install("mmcv==2.0.1", find_links=MMCV_INDEX)
    .pip_install("mmdet==3.1.0")
    .pip_install("mmpose==1.1.0", extra_options="--no-deps")
    .pip_install("json_tricks==3.17.3", "munkres==1.1.4", "xtcocotools==1.14.3", "scipy==1.11.4")
    .run_commands(
        f"git clone {MT_REPO} {MT_DIR} && git -C {MT_DIR} checkout {MT_COMMIT}",
        f"ln -s /weights {MT_DIR}/models",
        f"mkdir -p /root/.cache/torch/hub/checkpoints && curl -fsSL -o "
        f"/root/.cache/torch/hub/checkpoints/s3fd-619a316812.pth {S3FD_URL}",
    )
    .env({"MPLCONFIGDIR": "/tmp/mpl"})
    .add_local_python_source("avatar_gpu")
)
vol_musetalk = modal.Volume.from_name("avatar-weights-musetalk", create_if_missing=True)


# ----------------------------------------------------------------------------- weight downloaders (CPU only)
def _hf_sha(repo: str) -> str | None:
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(repo).sha
    except Exception:
        return None


@app.function(image=hf_image, volumes={"/weights": vol_flashhead}, cpu=2, memory=4096, timeout=3600,
              retries=0, max_containers=1, scaledown_window=2)
def download_flashhead(variant: str) -> dict:
    """Download FlashHead weights for 'lite' or 'pro' into the volume. CPU container, no GPU billed."""
    import json
    from huggingface_hub import snapshot_download

    t0 = time.time()
    patterns = {"lite": ["Model_Lite/*", "VAE_LTX/*"], "pro": ["Model_Pro/*", "VAE_Wan/*"]}[variant]
    snapshot_download("Soul-AILab/SoulX-FlashHead-1_3B", local_dir="/weights/SoulX-FlashHead-1_3B",
                      allow_patterns=patterns)
    snapshot_download("facebook/wav2vec2-base-960h", local_dir="/weights/wav2vec2-base-960h",
                      allow_patterns=["*.json", "model.safetensors", "*.txt"])
    info = {"variant": variant, "seconds": round(time.time() - t0, 1),
            "flashhead_sha": _hf_sha("Soul-AILab/SoulX-FlashHead-1_3B"), "wav2vec_sha": _hf_sha("facebook/wav2vec2-base-960h")}
    Path(f"/weights/.ready_flashhead_{variant}.json").write_text(json.dumps(info))
    vol_flashhead.commit()
    return info


@app.function(image=hf_image, volumes={"/weights": vol_infinitetalk}, cpu=4, memory=8192, timeout=7200,
              retries=0, max_containers=1, scaledown_window=2)
def download_infinitetalk() -> dict:
    """Download ~92 GB of InfiniteTalk, Wan 2.1 and LoRA weights. CPU container, no GPU billed."""
    import json
    from huggingface_hub import hf_hub_download, snapshot_download

    t0 = time.time()
    snapshot_download("Wan-AI/Wan2.1-I2V-14B-480P", local_dir="/weights/Wan2.1-I2V-14B-480P")
    snapshot_download("TencentGameMate/chinese-wav2vec2-base", local_dir="/weights/chinese-wav2vec2-base",
                      allow_patterns=["*.json", "pytorch_model.bin"])
    try:  # safetensors build of the same weights, published on a pull-request ref (per InfiniteTalk README)
        hf_hub_download("TencentGameMate/chinese-wav2vec2-base", "model.safetensors", revision="refs/pr/1",
                        local_dir="/weights/chinese-wav2vec2-base")
    except Exception as e:  # noqa: BLE001
        print(f"safetensors from refs/pr/1 unavailable ({type(e).__name__}); falling back to pytorch_model.bin")
    snapshot_download("MeiGen-AI/InfiniteTalk", local_dir="/weights/InfiniteTalk",
                      allow_patterns=["single/infinitetalk.safetensors"])
    snapshot_download("vrgamedevgirl84/Wan14BT2VFusioniX", local_dir="/weights",
                      allow_patterns=["FusionX_LoRa/Wan2.1_I2V_14B_FusionX_LoRA.safetensors"])
    info = {"seconds": round(time.time() - t0, 1), "wan_sha": _hf_sha("Wan-AI/Wan2.1-I2V-14B-480P"),
            "infinitetalk_sha": _hf_sha("MeiGen-AI/InfiniteTalk")}
    Path("/weights/.ready_infinitetalk.json").write_text(json.dumps(info))
    vol_infinitetalk.commit()
    return info


MT_DL_CPU, MT_DL_MEM_MIB, MT_DL_TIMEOUT_S = 2, 4096, 1800


@app.function(image=mt_download_image, volumes={"/weights": vol_musetalk}, cpu=MT_DL_CPU,
              memory=MT_DL_MEM_MIB, timeout=MT_DL_TIMEOUT_S, retries=0, max_containers=1, scaledown_window=2)
def download_musetalk() -> dict:
    """MuseTalk 1.5 weights, same sources as the repo's download_weights.sh (SyncNet and v1.0 skipped: not used)."""
    import json
    import urllib.request

    import gdown
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    hf = [("TMElyralab/MuseTalk", "musetalkV15/musetalk.json", "/weights"),
          ("TMElyralab/MuseTalk", "musetalkV15/unet.pth", "/weights"),
          ("stabilityai/sd-vae-ft-mse", "config.json", "/weights/sd-vae"),
          ("stabilityai/sd-vae-ft-mse", "diffusion_pytorch_model.bin", "/weights/sd-vae"),
          ("openai/whisper-tiny", "config.json", "/weights/whisper"),
          ("openai/whisper-tiny", "pytorch_model.bin", "/weights/whisper"),
          ("openai/whisper-tiny", "preprocessor_config.json", "/weights/whisper"),
          ("yzd-v/DWPose", "dw-ll_ucoco_384.pth", "/weights/dwpose")]
    for repo, name, d in hf:
        hf_hub_download(repo, name, local_dir=d)
    fp = Path("/weights/face-parse-bisent")
    fp.mkdir(parents=True, exist_ok=True)
    if not (fp / "79999_iter.pth").exists():  # Google Drive id from download_weights.sh
        gdown.download(id="154JgKpzCPW82qINcVieuPH3fZ2e0P812", output=str(fp / "79999_iter.pth"), quiet=False)
    if not (fp / "resnet18-5c106cde.pth").exists():
        urllib.request.urlretrieve("https://download.pytorch.org/models/resnet18-5c106cde.pth",
                                   fp / "resnet18-5c106cde.pth")
    files = {str(p.relative_to("/weights")): p.stat().st_size for p in Path("/weights").rglob("*")
             if p.is_file() and ".cache" not in p.parts}
    info = {"seconds": round(time.time() - t0, 1), "files": files, "total_gb": round(sum(files.values()) / 1e9, 3),
            "musetalk_sha": _hf_sha("TMElyralab/MuseTalk")}
    Path("/weights/.ready_musetalk.json").write_text(json.dumps(info))
    vol_musetalk.commit()
    return info


# ----------------------------------------------------------------------------- GPU classes
def _kw(key: str, image, volume) -> dict:
    s = MODELS[key]
    return dict(gpu=s.default_gpu, image=image, volumes={"/weights": volume}, cpu=s.cpu_cores, memory=s.mem_mib,
                timeout=s.run_timeout_s, startup_timeout=s.startup_timeout_s, scaledown_window=2,
                max_containers=1, retries=0, single_use_containers=True)


def _plain(obj):
    """JSON round-trip so the result holds only built-in types. The local client has no torch/numpy installed,
    and any torch-typed value (for example torch.__version__) makes the whole result fail to unpickle locally."""
    import json
    return json.loads(json.dumps(obj, default=str))


def _finish(res: dict, ready_at: float, t_call: float) -> dict:
    m = res["metrics"]
    m["container_boot_to_ready_s"] = round(ready_at - T_IMPORT, 3)
    m["method_s"] = round(time.time() - t_call, 3)
    m["container_total_s"] = round(time.time() - T_IMPORT, 3)
    return {"video_bytes": bytes(res["video_bytes"]), "metrics": _plain(m)}


RECOVER_CPU, RECOVER_MEM_MIB, RECOVER_TIMEOUT_S = 1, 4096, 300


@app.function(image=flashhead_image, cpu=RECOVER_CPU, memory=RECOVER_MEM_MIB, timeout=RECOVER_TIMEOUT_S,
              retries=0, max_containers=1, scaledown_window=2)
def fetch_call_result(call_id: str) -> dict:
    """CPU only, no GPU. Collects an already-finished GPU call whose stored result needs torch to unpickle,
    and returns it as plain types. Never re-runs the generation."""
    import modal
    res = modal.FunctionCall.from_id(call_id).get(timeout=60)
    return {"video_bytes": bytes(res["video_bytes"]), "metrics": _plain(res["metrics"])}


def _fh_enter(self, variant: str, compile_models: bool = False):
    from avatar_gpu.runners.flashhead import FlashHeadRunner
    self.runner = FlashHeadRunner(variant, compile_models=compile_models)
    self.runner.load()
    self.ready_at = time.time()


@app.cls(**_kw("flashhead-lite", flashhead_image, vol_flashhead))
class FlashHeadLite:
    @modal.enter()
    def _enter(self):
        _fh_enter(self, "lite")

    @modal.method()
    def generate(self, image_png: bytes, wav: bytes, seed: int = 42, use_face_crop: bool = False) -> dict:
        t = time.time()
        return _finish(self.runner.generate(image_png, wav, seed, use_face_crop), self.ready_at, t)


@app.cls(**_kw("flashhead-pro", flashhead_image, vol_flashhead))
class FlashHeadPro:
    @modal.enter()
    def _enter(self):
        _fh_enter(self, "pro")

    @modal.method()
    def generate(self, image_png: bytes, wav: bytes, seed: int = 42, use_face_crop: bool = False) -> dict:
        t = time.time()
        return _finish(self.runner.generate(image_png, wav, seed, use_face_crop), self.ready_at, t)


def _it_generate(profile: str, image_png: bytes, wav: bytes, prompt, seed: int, audio_seconds: float,
                 cond_video: bytes, size: str) -> dict:
    from avatar_gpu.runners.infinitetalk import InfiniteTalkRunner
    t = time.time()
    res = InfiniteTalkRunner(profile).generate(image_png, wav, prompt, seed, audio_seconds, cond_video, size)
    # InfiniteTalk loads weights inside generate(), so "ready" is the moment generate() starts.
    return _finish(res, t, t)


@app.cls(**_kw("infinitetalk-fast", infinitetalk_image, vol_infinitetalk))
class InfiniteTalkFast:
    @modal.method()
    def generate(self, image_png: bytes, wav: bytes, prompt: str | None = None, seed: int = 42,
                 audio_seconds: float = 10.0, cond_video: bytes = b"", size: str = "infinitetalk-480") -> dict:
        return _it_generate("fusionx_fast", image_png, wav, prompt, seed, audio_seconds, cond_video, size)


@app.cls(**_kw("musetalk-v15", musetalk_image, vol_musetalk))
class MuseTalkV15:
    @modal.method()
    def generate(self, video_mp4: bytes, wav: bytes, batch_size: int = 16) -> dict:
        from avatar_gpu.runners.musetalk import MuseTalkRunner
        t = time.time()
        res = MuseTalkRunner().generate(video_mp4, wav, batch_size=batch_size)
        return _finish(res, t, t)  # models load inside generate(), like InfiniteTalk


@app.cls(**_kw("infinitetalk-standard", infinitetalk_image, vol_infinitetalk))
class InfiniteTalkStandard:
    @modal.method()
    def generate(self, image_png: bytes, wav: bytes, prompt: str | None = None, seed: int = 42,
                 audio_seconds: float = 10.0, cond_video: bytes = b"", size: str = "infinitetalk-480") -> dict:
        return _it_generate("standard", image_png, wav, prompt, seed, audio_seconds, cond_video, size)
