"""InfiniteTalk runner (runs inside the Modal GPU container).

Calls the repository's own `generate()` with arguments built by its own parser, and wraps the pipeline
methods with timers. The `fusionx_fast` profile mirrors the community Modal deployment
(https://github.com/Square-Zero-Labs/modal-infinitetalk): FusionX LoRA, 8 steps, TeaCache, APG.
The `standard` profile uses the repository defaults (40 steps, text CFG 5, audio CFG 4).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

from .common import VramSampler, environment_info, torch_peaks

FPS = 25


def frame_plan(audio_seconds: float) -> tuple[int, int, str]:
    """Return (chunk_frame_num, max_frame_num, mode). Frame counts must be 4n+1 (model constraint).

    Mirrors the reference deployment: leave a 5-frame buffer under the audio embedding length.
    """
    emb_frames = int(audio_seconds * FPS)
    usable = max(5, emb_frames - 5)
    n = max(1, (usable - 1) // 4)
    total = 4 * n + 1
    if total > 81:
        return 81, total, "streaming"
    return total, total, "clip"


PROFILES = {
    "fusionx_fast": {"steps": 8, "shift": 3.0, "text_cfg": 1.0, "audio_cfg": 6.0, "motion_frame": 25,
                     "teacache": True, "teacache_thresh": 0.3, "apg": True, "color_correction": 0.2,
                     "lora": True, "persistent_params": 500_000_000},
    "standard": {"steps": 40, "shift": 7.0, "text_cfg": 5.0, "audio_cfg": 4.0, "motion_frame": 9,
                 "teacache": False, "teacache_thresh": 0.2, "apg": False, "color_correction": 1.0,
                 "lora": False, "persistent_params": None},
}


class InfiniteTalkRunner:
    def __init__(self, profile: str, *, weights: str = "/weights", repo: str = "/opt/infinitetalk"):
        assert profile in PROFILES
        self.profile, self.weights, self.repo = profile, weights, repo
        self.cfg = PROFILES[profile]
        self.sampler = VramSampler()

    def generate(self, image_bytes: bytes, wav_bytes: bytes, prompt: str | None, seed: int,
                 audio_seconds: float, cond_video: bytes = b"", size: str = "infinitetalk-480") -> dict:
        """cond_video: prepared 25 fps H.264 reference (video-to-video). The repo reads one reference frame at the
        start of every chunk from this file (wan/multitalk.py), so the clip must cover the whole voiceover."""
        assert size in ("infinitetalk-480", "infinitetalk-720"), size
        os.chdir(self.repo)
        if self.repo not in sys.path:
            sys.path.insert(0, self.repo)
        os.environ.update({"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0"})
        import torch

        import generate_infinitetalk as gi
        import wan

        timings: dict = {"pipeline_init_s": None, "generate_calls_s": []}
        orig_init = wan.InfiniteTalkPipeline.__init__
        orig_gen = wan.InfiniteTalkPipeline.generate_infinitetalk

        def timed_init(self, *a, **k):
            t = time.time()
            r = orig_init(self, *a, **k)
            torch.cuda.synchronize()
            timings["pipeline_init_s"] = time.time() - t
            return r

        def timed_gen(self, *a, **k):
            torch.cuda.synchronize()
            t = time.time()
            r = orig_gen(self, *a, **k)
            torch.cuda.synchronize()
            timings["generate_calls_s"].append(time.time() - t)
            return r

        wan.InfiniteTalkPipeline.__init__ = timed_init
        wan.InfiniteTalkPipeline.generate_infinitetalk = timed_gen

        chunk_frames, max_frames, mode = frame_plan(audio_seconds)
        c, w_ = self.cfg, self.weights
        with tempfile.TemporaryDirectory(prefix="it_") as td:
            td = Path(td)
            img = td / ("host.mp4" if cond_video else "host.png")
            wav = td / "audio.wav"
            img.write_bytes(cond_video or image_bytes)
            wav.write_bytes(wav_bytes)
            inp = td / "input.json"
            inp.write_text(json.dumps({"prompt": prompt or "a person is talking naturally to the camera",
                                       "cond_video": str(img), "cond_audio": {"person1": str(wav)}}))
            save_base = td / "result"
            argv = ["generate_infinitetalk.py", "--task", "infinitetalk-14B", "--size", size,
                    "--frame_num", str(chunk_frames), "--max_frame_num", str(max_frames),
                    "--ckpt_dir", f"{w_}/Wan2.1-I2V-14B-480P",
                    "--wav2vec_dir", f"{w_}/chinese-wav2vec2-base",
                    "--infinitetalk_dir", f"{w_}/InfiniteTalk/single/infinitetalk.safetensors",
                    "--input_json", str(inp), "--mode", mode, "--motion_frame", str(c["motion_frame"]),
                    "--sample_steps", str(c["steps"]), "--sample_shift", str(c["shift"]),
                    "--sample_text_guide_scale", str(c["text_cfg"]), "--sample_audio_guide_scale", str(c["audio_cfg"]),
                    "--color_correction_strength", str(c["color_correction"]), "--offload_model", "False",
                    "--base_seed", str(seed), "--save_file", str(save_base), "--audio_save_dir", str(td / "emb")]
            if c["persistent_params"] is not None:
                argv += ["--num_persistent_param_in_dit", str(c["persistent_params"])]
            if c["lora"]:
                argv += ["--lora_dir", f"{w_}/FusionX_LoRa/Wan2.1_I2V_14B_FusionX_LoRA.safetensors",
                         "--lora_scale", "1.0"]
            if c["teacache"]:
                argv += ["--use_teacache", "--teacache_thresh", str(c["teacache_thresh"])]
            if c["apg"]:
                argv += ["--use_apg", "--apg_momentum", "-0.75", "--apg_norm_threshold", "55"]

            old_argv = sys.argv
            sys.argv = argv
            try:
                args = gi._parse_args()
            finally:
                sys.argv = old_argv

            torch.cuda.reset_peak_memory_stats()
            self.sampler.start()
            t0 = time.time()
            gi.generate(args)
            torch.cuda.synchronize()
            total_s = time.time() - t0
            peak = self.sampler.stop()
            out = Path(str(save_base) + ".mp4")
            video_bytes = out.read_bytes()

        gen_s = sum(timings["generate_calls_s"])
        init_s = timings["pipeline_init_s"] or 0.0
        return {
            "video_bytes": video_bytes,
            "metrics": {
                **torch_peaks(), "peak_nvidia_smi_gb": round(peak / 1024, 3) if peak else None,
                "profile": self.profile, "settings": {k: v for k, v in c.items()}, "size": size,
                "input_kind": "video" if cond_video else "image",
                "chunk_frame_num": chunk_frames, "max_frame_num": max_frames, "mode": mode,
                "pipeline_init_s": round(init_s, 3), "inference_s": round(gen_s, 3),
                "other_s": round(total_s - init_s - gen_s, 3),
                "generate_total_s": round(total_s, 3), "generate_calls": len(timings["generate_calls_s"]),
                "frames_requested": max_frames, "fps": FPS,
                "realtime_factor": round((max_frames / FPS) / gen_s, 4) if gen_s else None,
                "seed": seed, "env": environment_info(),
                "note": "model_load_s and weight offload setup are inside pipeline_init_s and other_s",
            },
        }
