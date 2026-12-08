"""SoulX-FlashHead runner (runs inside the Modal GPU container).

The generation loop follows `generate_video.py` (stream audio mode) from
https://github.com/Soul-AILab/SoulX-FlashHead at the pinned commit, with timing added around each stage.
Original code: Copyright the Alibaba Wan Team / SoulX-FlashHead authors, Apache-2.0.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

from .common import VramSampler, environment_info, torch_peaks


class FlashHeadRunner:
    def __init__(self, variant: str, *, weights: str = "/weights", repo: str = "/opt/flashhead",
                 compile_models: bool = False, fp8: bool = False):
        assert variant in ("lite", "pro")
        self.variant, self.weights, self.repo = variant, weights, repo
        self.compile_models, self.fp8 = compile_models, fp8
        self.sampler = VramSampler()
        self.pipeline = None
        self.load_info: dict = {}

    def load(self) -> dict:
        t0 = time.time()
        os.chdir(self.repo)  # the repo opens flash_head/configs/infer_params.yaml relative to its root
        if self.repo not in sys.path:
            sys.path.insert(0, self.repo)
        import torch

        import flash_head.src.pipeline.flash_head_pipeline as fp
        # Eager mode by default: torch.compile "max-autotune" and the vLLM FP8 path add minutes of GPU time
        # at startup and need extra dependencies. Both are opt-in so the baseline is measured honestly.
        fp.USE_FP8_GEMM = self.fp8
        fp.COMPILE_MODEL = self.compile_models
        fp.COMPILE_VAE = self.compile_models
        from flash_head.inference import get_pipeline

        torch.cuda.reset_peak_memory_stats()
        self.sampler.start()
        t1 = time.time()
        self.pipeline = get_pipeline(
            world_size=1, ckpt_dir=f"{self.weights}/SoulX-FlashHead-1_3B", model_type=self.variant,
            wav2vec_dir=f"{self.weights}/wav2vec2-base-960h")
        torch.cuda.synchronize()
        self.load_info = {"import_s": round(t1 - t0, 3), "model_load_s": round(time.time() - t1, 3),
                          "compile_models": self.compile_models, "fp8_gemm": self.fp8}
        return self.load_info

    def generate(self, image_bytes: bytes, wav_bytes: bytes, seed: int = 42, use_face_crop: bool = False) -> dict:
        import librosa
        import numpy as np
        import torch
        from flash_head.inference import (get_audio_embedding, get_base_data, get_infer_params, run_pipeline)
        from generate_video import save_video

        with tempfile.TemporaryDirectory(prefix="fh_") as td:
            td = Path(td)
            img, wav, out = td / "host.png", td / "audio.wav", td / "out.mp4"
            img.write_bytes(image_bytes)
            wav.write_bytes(wav_bytes)

            t = time.time()
            get_base_data(self.pipeline, cond_image_path_or_dir=str(img), base_seed=seed, use_face_crop=use_face_crop)
            torch.cuda.synchronize()
            prepare_s = time.time() - t

            p = get_infer_params()
            sr, fps = p["sample_rate"], p["tgt_fps"]
            frame_num, motion = p["frame_num"], p["motion_frames_num"]
            slice_len = frame_num - motion
            speech, _ = librosa.load(str(wav), sr=sr, mono=True)
            samples_per_slice = slice_len * sr // fps
            cached = sr * p["cached_audio_duration"]
            end_idx = p["cached_audio_duration"] * fps
            start_idx = end_idx - frame_num
            dq = deque([0.0] * cached, maxlen=cached)
            rem = len(speech) % samples_per_slice
            if rem:
                speech = np.concatenate([speech, np.zeros(samples_per_slice - rem, dtype=speech.dtype)])
            slices = speech.reshape(-1, samples_per_slice)

            chunk_s, frames = [], []
            t_inf = time.time()
            for slice_ in slices:
                torch.cuda.synchronize()
                c0 = time.time()
                dq.extend(slice_.tolist())
                emb = get_audio_embedding(self.pipeline, np.array(dq), start_idx, end_idx)
                video = run_pipeline(self.pipeline, emb)[motion:]
                torch.cuda.synchronize()
                chunk_s.append(time.time() - c0)
                frames.append(video.cpu())
            inference_s = time.time() - t_inf

            t = time.time()
            save_video(frames, str(out), str(wav), fps=fps)
            encode_s = time.time() - t
            n_frames = int(sum(f.shape[0] for f in frames))
            h, w = int(frames[0].shape[1]), int(frames[0].shape[2])
            video_bytes = out.read_bytes()

        peak = self.sampler.stop()
        return {
            "video_bytes": video_bytes,
            "metrics": {
                **self.load_info, **torch_peaks(), "peak_nvidia_smi_gb": round(peak / 1024, 3) if peak else None,
                "prepare_host_s": round(prepare_s, 3), "inference_s": round(inference_s, 3),
                "encode_mux_s": round(encode_s, 3), "chunks": len(chunk_s),
                "first_chunk_s": round(chunk_s[0], 3),
                "steady_chunk_mean_s": round(sum(chunk_s[1:]) / max(1, len(chunk_s) - 1), 3),
                "chunk_s": [round(c, 3) for c in chunk_s], "frames": n_frames, "fps": fps,
                "frame_width": w, "frame_height": h, "video_seconds_generated": round(n_frames / fps, 3),
                "effective_gen_fps": round(n_frames / inference_s, 2) if inference_s else None,
                "realtime_factor": round((n_frames / fps) / inference_s, 3) if inference_s else None,
                "variant": self.variant, "seed": seed, "env": environment_info(),
            },
        }
