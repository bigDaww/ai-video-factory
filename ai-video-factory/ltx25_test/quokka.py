"""Experimental LTX-2.5 lip-sync variant: a port of the QuokkaiLab fix workflow onto our cached weights.

Source: https://github.com/sducly/quokkai-lab-ltx25-lipsync-fix (MIT), tree 4f63ad96, workflows/ltx25-quokkailab-fix.json
and custom_nodes/quokkailab_audio/{timing,driver}.py. Kept from that graph:
  * image-to-video with LTXVImgToVideoInplace (strength 0.7) at frame 0, no end-frame guide
  * conditioning audio -> TrimAudioDuration -> LTXVAudioVAEEncode -> SetLatentNoiseMask(SolidMask 0): frozen audio,
    and the SAME frozen latent concatenated into BOTH sampling stages
  * stage 1 at half size, 8 steps, CFGGuider cfg 1, euler_ancestral, sigmas 1 .. 0 (distilled schedule)
  * LTXVLatentUpsampler x2, LTXVImgToVideoInplace 0.7 again, stage 2: 3 steps, euler, sigmas 0.85, 0.725, 0.4219, 0
  * ringmod70 conditioning copy (70 Hz amplitude modulation, 180-6500 Hz band-pass) of mono speech; clean audio is
    muxed, the processed copy only conditions the model
  * speech placement: trim silence at -40 dBFS keeping 20 ms, 0.5 s before / 1.0 s after / 0.3 s safety
Deliberate differences (documented in the report): int8 transformer and text encoder instead of bf16 (no new
downloads), 16:9 1280x704 instead of 9:16 576x1024, frame counts on a whole-second grid (25/49/73/97, so the
template's LTXLongformWrite can trim the extra frame and mux the clean track), stereo clean soundtrack.
"""
from __future__ import annotations

import array
import io
import math
import subprocess
import tempfile
import wave
from pathlib import Path

FPS = 24
W1, H1 = 640, 352  # stage 1; x2 upsampler -> 1280x704
STAGE1_SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
STAGE2_SIGMAS = "0.85, 0.7250, 0.4219, 0.0"
MAX_FRAMES = 97  # Quokka ceiling is 113 frames (5 s); 97 is the largest whole-second 24m+1 count below it
THRESH, KEEP_MS, BEFORE_S, AFTER_S, SAFETY_S = 0.01, 20, 0.5, 1.0, 0.3
NEGATIVE = ("identity change, distorted face, extra limbs, frozen mouth, poor lip sync, mouth deformation, "
            "extra teeth, camera movement, zoom, morphing")
UNET = "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
CLIP = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
UPSCALER = "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"


class AudioError(ValueError):
    pass


def positive_prompt(say: str | None) -> str:
    if say:
        lead = f'A person faces the camera and says in English: "{say.strip()}"'
    else:  # Quokka README: visual-only wording is allowed and avoided subtitle artifacts on some clips
        lead = "A person faces the camera and speaks in English."
    return lead + " Natural lip and jaw movements follow the speech. The head remains mostly still. " \
                  "Static camera, consistent lighting."


# ----------------------------------------------------------------------------- local: speech placement
def _pcm(ffmpeg: str, src: Path, start: float, window: float, channels: int) -> tuple[array.array, int]:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "a.wav"
        p = subprocess.run([ffmpeg, "-hide_banner", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{window:.3f}",
                            "-i", str(src), "-vn", "-ac", str(channels), "-ar", "48000", "-c:a", "pcm_s16le", str(out)],
                           capture_output=True, text=True)
        if p.returncode != 0 or not out.exists():
            raise AudioError(f"Could not read audio {src}: {p.stderr[-400:]}")
        with wave.open(str(out), "rb") as w:
            sr, data = w.getframerate(), w.readframes(w.getnframes())
    a = array.array("h")
    a.frombytes(data)
    return a, sr


def _wav(samples: array.array, sr: int, channels: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def place_speech(ffmpeg: str, src: Path, start: float, window: float) -> dict:
    """Port of QuokkaiLab AudioTiming (trim, pad, fit the frame grid) for one speech window. Pure Python."""
    mono, sr = _pcm(ffmpeg, src, start, window, 1)
    stereo, _ = _pcm(ffmpeg, src, start, window, 2)
    n = min(len(mono), len(stereo) // 2)
    if n < 32:
        raise AudioError("Speech window is empty")
    peak = max(abs(x) for x in mono[:n])
    if peak >= 32767:
        raise AudioError("Speech is clipped at full scale; use an unclipped section")
    lim = THRESH * 32768
    active = [i for i in range(n) if abs(mono[i]) > lim]
    if not active:
        raise AudioError("No speech above -40 dBFS in this window")
    keep = round(KEEP_MS * sr / 1000)
    s0, s1 = max(0, active[0] - keep), min(n, active[-1] + 1 + keep)
    raw = (s1 - s0) / sr
    max_eff = MAX_FRAMES / FPS
    before, after, safety = BEFORE_S, AFTER_S, SAFETY_S
    over = max(0.0, raw + before + after + safety - max_eff)
    for name in ("safety", "after", "before"):  # same reduction order as the QuokkaiLab timing node
        v = {"safety": safety, "after": after, "before": before}[name]
        cut = min(v, over)
        over -= cut
        if name == "safety":
            safety -= cut
        elif name == "after":
            after -= cut
        else:
            before -= cut
    if over > 1e-6:
        raise AudioError(f"Speech is {raw:.2f} s after trimming; at most {max_eff:.2f} s fits. "
                         f"Shorten --window by about {over:.2f} s or move --start.")
    desired = raw + before + after + safety
    m = max(1, math.ceil((desired * FPS - 1) / 24))
    frames = min(MAX_FRAMES, 1 + 24 * m)
    eff = frames / FPS
    before_n = round(before * sr)
    tail_n = max(0, round((eff - (raw + before)) * sr))
    clean = array.array("h", [0] * (2 * before_n))
    clean.extend(stereo[2 * s0:2 * s1])
    clean.extend([0] * (2 * tail_n))
    window_mono = mono[:n]
    return {
        "frames": frames, "seconds_kept": (frames - 1) // FPS, "trim_s": (frames - 1 + 1e-4) / FPS,
        "clean_wav": _wav(clean, sr, 2),
        "cond": {"wav": _wav(window_mono, sr, 1), "start": s0, "end": s1, "before": before_n, "tail": tail_n},
        "info": {"path": str(src), "window_start_s": start, "window_s": window, "sample_rate": sr,
                 "speech_trimmed_s": round(raw, 3), "speech_offset_in_window_s": round(s0 / sr, 3),
                 "silence_before_s": round(before, 3), "silence_after_s": round(eff - raw - before, 3),
                 "frames_generated": frames, "seconds": (frames - 1) // FPS,
                 "conditioning": "mono ringmod70 copy", "soundtrack": "clean stereo, same placement"},
    }


# ----------------------------------------------------------------------------- container: ringmod70 driver
def make_cond(cond: dict) -> bytes:
    """QuokkaiLab driver.make_driver applied to the mono window, then the shared placement. Runs in the GPU
    container, where ComfyUI's numpy and scipy are installed. Returns a float32 WAV holding PCM24 values."""
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import butter, sosfiltfilt

    sr, pcm = wavfile.read(io.BytesIO(cond["wav"]))
    x = (pcm.astype(np.float64) / 32768.0).reshape(-1, 1)
    active = np.flatnonzero(np.mean(np.abs(x), axis=1) > THRESH)
    if not len(active):
        raise ValueError("No speech detected above -40 dBFS.")
    t = np.arange(len(x), dtype=np.float64) / sr
    y = x * (0.55 + 0.45 * np.cos(2 * np.pi * 70 * t))[:, None]
    y = sosfiltfilt(butter(2, [180, 6500], btype="bandpass", fs=sr, output="sos"), y, axis=0)
    peak = float(np.max(np.abs(y)))
    if peak:
        y *= 0.95 / peak
    y[:active[0] + 1] = x[:active[0] + 1]
    y[active[-1]:] = x[active[-1]:]
    y[x == 0] = 0
    y = np.round(y * 8388608.0) / 8388608.0  # PCM24 quantisation, as the original writes PCM_24
    crossings = np.flatnonzero(np.mean(np.abs(y), axis=1) > THRESH)
    if (not np.isfinite(y).all() or np.max(np.abs(y)) >= 1
            or not np.array_equal(crossings[[0, -1]], active[[0, -1]])):
        raise ValueError("Conditioning audio violates timing invariants.")
    placed = np.concatenate([np.zeros(cond["before"]), y[cond["start"]:cond["end"], 0], np.zeros(cond["tail"])])
    buf = io.BytesIO()
    wavfile.write(buf, sr, placed.astype(np.float32))
    return buf.getvalue()


# ----------------------------------------------------------------------------- API prompt
def build_prompt(stem: str, frames: int, trim_s: float, seconds_kept: int, prompt: str, seed: int,
                 stage1_sampler: str = "euler_ancestral") -> dict:
    def n(cls, **inputs):
        return {"class_type": cls, "inputs": inputs}

    return {
        "1": n("UNETLoader", unet_name=UNET, weight_dtype="default"),
        "2": n("CLIPLoader", clip_name=CLIP, type="ltxv", device="default"),
        "3": n("VAELoader", vae_name="ltx-2.5-video-vae-bf16.safetensors"),
        "4": n("VAELoader", vae_name="ltx-2.5-audio-vae-bf16.safetensors"),
        "5": n("LatentUpscaleModelLoader", model_name=UPSCALER),
        "10": n("CLIPTextEncode", text=prompt, clip=["2", 0]),
        "11": n("CLIPTextEncode", text=NEGATIVE, clip=["2", 0]),
        "12": n("LTXVConditioning", positive=["10", 0], negative=["11", 0], frame_rate=float(FPS)),
        "20": n("LoadImage", image=f"{stem}.png"),
        "21": n("LTXVPreprocess", image=["20", 0], img_compression=18),
        "22": n("EmptyLTXVLatentVideo", width=W1, height=H1, length=frames, batch_size=1),
        "23": n("LTXVImgToVideoInplace", vae=["3", 0], image=["21", 0], latent=["22", 0], strength=0.7, bypass=False),
        # Frozen conditioning audio, shared by both stages
        "30": n("LoadAudio", audio=f"{stem}_cond.wav"),
        "31": n("TrimAudioDuration", audio=["30", 0], start_index=0.0, duration=trim_s),
        "32": n("LTXVAudioVAEEncode", audio=["31", 0], audio_vae=["4", 0]),
        "33": n("SolidMask", value=0.0, width=1024, height=1024),
        "34": n("SetLatentNoiseMask", samples=["32", 0], mask=["33", 0]),
        # Stage 1: 8 steps at half size
        "40": n("LTXVConcatAVLatent", video_latent=["23", 0], audio_latent=["34", 0]),
        "41": n("RandomNoise", noise_seed=seed),
        "42": n("KSamplerSelect", sampler_name=stage1_sampler),
        "43": n("ManualSigmas", sigmas=STAGE1_SIGMAS),
        "44": n("CFGGuider", model=["1", 0], positive=["12", 0], negative=["12", 1], cfg=1.0),
        "45": n("SamplerCustomAdvanced", noise=["41", 0], guider=["44", 0], sampler=["42", 0], sigmas=["43", 0],
                latent_image=["40", 0]),
        "46": n("LTXVSeparateAVLatent", av_latent=["45", 0]),
        # Stage 2: x2 latent upscale, 3 steps, the SAME frozen audio
        "50": n("LTXVLatentUpsampler", samples=["46", 0], upscale_model=["5", 0], vae=["3", 0]),
        "51": n("LTXVImgToVideoInplace", vae=["3", 0], image=["21", 0], latent=["50", 0], strength=0.7, bypass=False),
        "52": n("LTXVConcatAVLatent", video_latent=["51", 0], audio_latent=["34", 0]),
        "53": n("RandomNoise", noise_seed=seed),
        "54": n("KSamplerSelect", sampler_name="euler"),
        "55": n("ManualSigmas", sigmas=STAGE2_SIGMAS),
        "56": n("CFGGuider", model=["1", 0], positive=["12", 0], negative=["12", 1], cfg=1.0),
        "57": n("SamplerCustomAdvanced", noise=["53", 0], guider=["56", 0], sampler=["54", 0], sigmas=["55", 0],
                latent_image=["52", 0]),
        "58": n("LTXVSeparateAVLatent", av_latent=["57", 0]),
        "60": n("VAEDecodeTiled", samples=["58", 0], vae=["3", 0], tile_size=512, overlap=64, temporal_size=128,
                temporal_overlap=32),
        # Clean soundtrack: the template's Write node drops the extra frame and muxes this track
        "70": n("LoadAudio", audio=f"{stem}.wav"),
        "71": n("LTXLongformWrite", images=["60", 0], original_audio=["70", 0], chunk_audio=["70", 0],
                chunk_index=0, total_chunks=1, duration=seconds_kept, fps=FPS, session=stem,
                filename=f"{stem}.mp4", stop_when_done=True),
    }
