"""MuseTalk 1.5 runner (runs inside the Modal GPU container).

Calls the repo's own `scripts.inference.main()` (pinned commit) with its v1.5 defaults, and times the stages by
wrapping the functions it imports. MuseTalk regenerates only a 256x256 lower-face crop per frame and pastes it back
into the original frame, so framing, background, body and hands are the reference video's own pixels.
Note: main() catches its own exceptions and only prints them, so a missing output file is treated as a failure.
Original code: Copyright Tencent Music Entertainment Group, MIT License.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

from .common import VramSampler, environment_info, torch_peaks

REPO = "/opt/musetalk"


class MuseTalkRunner:
    def __init__(self, repo: str = REPO):
        self.repo = repo
        self.sampler = VramSampler()

    def generate(self, video_bytes: bytes, wav_bytes: bytes, batch_size: int = 16) -> dict:
        os.chdir(self.repo)  # the repo opens ./models/... and ./musetalk/utils/dwpose/... relative to its root
        # preprocessing.py does `from face_detection import ...`, a package that lives in musetalk/utils
        for p in (self.repo, f"{self.repo}/musetalk/utils"):
            if p not in sys.path:
                sys.path.insert(0, p)
        import torch

        torch.cuda.reset_peak_memory_stats()
        self.sampler.start()
        t0 = time.time()
        import scripts.inference as si  # imports DWPose + S3FD and loads them onto the GPU (module level)
        import_s = time.time() - t0
        timings = {"model_load_s": 0.0, "landmarks_s": 0.0, "blend_s": 0.0, "blend_frames": 0}

        def wrap(name, key, count=None):
            orig = getattr(si, name)

            def f(*a, **k):
                t = time.time()
                r = orig(*a, **k)
                timings[key] += time.time() - t
                if count:
                    timings[count] += 1
                return r
            setattr(si, name, f)

        wrap("load_all_model", "model_load_s")
        wrap("get_landmark_and_bbox", "landmarks_s")
        wrap("get_image", "blend_s", "blend_frames")

        with tempfile.TemporaryDirectory(prefix="mt_") as td:
            td = Path(td)
            ref, wav = td / "reference.mp4", td / "narration.wav"
            ref.write_bytes(video_bytes)
            wav.write_bytes(wav_bytes)
            cfg = td / "task.yaml"
            cfg.write_text(f"task_0:\n  video_path: {ref}\n  audio_path: {wav}\n  result_name: out.mp4\n")
            res_dir = td / "results"
            args = argparse.Namespace(  # same defaults as the argparse block in scripts/inference.py
                ffmpeg_path="/usr/bin", gpu_id=0, vae_type="sd-vae",
                unet_config="./models/musetalkV15/musetalk.json", unet_model_path="./models/musetalkV15/unet.pth",
                whisper_dir="./models/whisper", inference_config=str(cfg), bbox_shift=0, result_dir=str(res_dir),
                extra_margin=10, fps=25, audio_padding_length_left=2, audio_padding_length_right=2,
                batch_size=batch_size, output_vid_name="out.mp4", use_saved_coord=False, saved_coord=False,
                use_float16=True, parsing_mode="jaw", left_cheek_width=90, right_cheek_width=90, version="v15")
            t1 = time.time()
            si.main(args)
            torch.cuda.synchronize()
            main_s = time.time() - t1
            out = res_dir / "v15" / "out.mp4"
            if not out.exists():
                raise RuntimeError("MuseTalk wrote no output video; see the container log for "
                                   "'Error occurred during processing'")
            video_bytes = out.read_bytes()
        peak = self.sampler.stop()
        rest = main_s - timings["model_load_s"] - timings["landmarks_s"] - timings["blend_s"]
        return {
            "video_bytes": video_bytes,
            "metrics": {
                **torch_peaks(), "peak_nvidia_smi_gb": round(peak / 1024, 3) if peak else None,
                "import_s": round(import_s, 3), "model_load_s": round(timings["model_load_s"], 3),
                "landmarks_s": round(timings["landmarks_s"], 3), "blend_s": round(timings["blend_s"], 3),
                "blend_frames": timings["blend_frames"],
                "inference_s": round(rest, 3),  # frame extraction + VAE encode + UNet + decode + ffmpeg encode/mux
                "generation_total_s": round(main_s - timings["model_load_s"], 3),
                "batch_size": batch_size, "version": "v15", "use_float16": True, "env": environment_info(),
                "note": "inference_s = main() minus model loading, landmarks and blending",
            },
        }
