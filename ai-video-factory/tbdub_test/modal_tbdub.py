"""Standalone TBDub 1.1 Student (two-step) inference test on a Modal L4. Never run here; run it yourself:

    python -m tbdub_test plan
    python -m tbdub_test download --approve-spend
    python -m tbdub_test run --video host.mp4 --audio narration.wav --approve-spend

Uses the official repo (pinned commit) and its own CLI with the README's Student command plus --cpu-offload.
Weights are downloaded on Modal into the `avatar-weights-tbdub` volume; nothing heavy is installed locally.
Spending goes through the shared budget ledger (group "tbdub", cap $0.50). Each call has hard timeouts and
retries=0, so a run cannot cost more than its reservation. Outputs: data/clips and data/benchmarks.
Code and weights: Apache-2.0 (TBDub model card and LICENSE). Derived from X-Dub and DiffSynth-Studio (NOTICE.md).
"""
from __future__ import annotations

import time
from pathlib import Path

import modal

T0 = time.time()  # inside a container this is the container start (module import)

REPO = "https://github.com/TaoLiveAIGC/TBDub.git"
COMMIT = "19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3"  # master, 2026-09-12, V1.1
REPO_DIR, W = "/opt/tbdub", "/weights"
STUDENT_BYTES = 12_591_523_048  # from the model card
LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
                  "float16/1/face_landmarker.task")
LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

# Hard caps. Run cap is an unmeasured estimate for 5 s of video: ~1-2 min loading 15 GB of weights, CPU face
# preprocessing, two-step DiT with offload, VAE decode, paste-back.
GPU, CPU, MEM_MIB = "L4", 4, 32768  # model card: Student offload peaks 15.01 GiB GPU, 21.3 GiB host RAM (15 s clip)
STARTUP_TIMEOUT_S, RUN_TIMEOUT_S = 300, 900
DL_CPU, DL_MEM_MIB, DL_TIMEOUT_S = 2, 4096, 1800
GROUP, CAP_USD = "tbdub", 0.50
SECONDS = 5.0

app = modal.App("tbdub-student-test")
vol = modal.Volume.from_name("avatar-weights-tbdub", create_if_missing=True)

dl_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub==0.36.2", "hf_transfer==0.1.9")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_python_source("tbdub_test")  # last step: Modal forbids build steps after add_local_*
)
# Validated stack from the TBDub README: Python 3.10, torch 2.9.0 / torchvision 0.24.0 (CUDA 12.8), requirements.txt.
gpu_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.9.0", "torchvision==0.24.0", index_url="https://download.pytorch.org/whl/cu128")
    .run_commands(f"git clone {REPO} {REPO_DIR} && git -C {REPO_DIR} checkout {COMMIT}",
                  f"pip install -r {REPO_DIR}/requirements.txt")
    .env({"MPLCONFIGDIR": "/tmp/mpl"})
    .add_local_python_source("tbdub_test", "ltx25_test")  # ltx25_test.quokka: optional ringmod70 conditioning
)


@app.function(image=dl_image, volumes={W: vol}, cpu=DL_CPU, memory=DL_MEM_MIB, timeout=DL_TIMEOUT_S,
              retries=0, max_containers=1, scaledown_window=2)
def download() -> dict:
    """Student checkpoint + shared files, exactly the README's Student download list (~15.27 GB). CPU only."""
    import hashlib
    import json
    import urllib.request

    from huggingface_hub import hf_hub_download

    t = time.time()
    for repo, name, sub in [("TaoLiveAIGC/TBDub", "config.json", ""), ("TaoLiveAIGC/TBDub", "null_prompt_emb.pt", ""),
                            ("TaoLiveAIGC/TBDub", "tbdub_student.safetensors", ""),
                            ("KlingTeam/X-Dub", "Wan2.2_VAE.safetensors", ""),
                            ("facebook/hubert-large-ll60k", "config.json", "hubert-large-ll60k"),
                            ("facebook/hubert-large-ll60k", "preprocessor_config.json", "hubert-large-ll60k"),
                            ("facebook/hubert-large-ll60k", "pytorch_model.bin", "hubert-large-ll60k")]:
        hf_hub_download(repo, name, local_dir=f"{W}/{sub}".rstrip("/"))
    lm = Path(W) / "face_landmarker.task"
    if not lm.exists():
        urllib.request.urlretrieve(LANDMARKER_URL, lm)
    if hashlib.sha256(lm.read_bytes()).hexdigest() != LANDMARKER_SHA256:
        lm.unlink()
        raise RuntimeError("face_landmarker.task checksum mismatch")
    size = (Path(W) / "tbdub_student.safetensors").stat().st_size
    if size != STUDENT_BYTES:
        raise RuntimeError(f"tbdub_student.safetensors is {size} bytes, expected {STUDENT_BYTES}")
    files = {str(p.relative_to(W)): p.stat().st_size for p in Path(W).rglob("*") if p.is_file() and ".cache" not in p.parts}
    info = {"seconds": round(time.time() - t, 1), "total_gb": round(sum(files.values()) / 1e9, 3), "files": files}
    Path(W, ".ready_tbdub_student.json").write_text(json.dumps(info))
    vol.commit()
    return info


@app.function(image=gpu_image, gpu=GPU, cpu=CPU, memory=MEM_MIB, volumes={W: vol}, timeout=RUN_TIMEOUT_S,
              startup_timeout=STARTUP_TIMEOUT_S, retries=0, max_containers=1, scaledown_window=2,
              single_use_containers=True)
def dub(video_mp4: bytes, wav: bytes, audio_conditioning: str = "none") -> dict:
    """Official CLI, Student settings from the README, with --cpu-offload for the 24 GB-class L4.

    audio_conditioning="ringmod70" (experimental): the CLI's --audio (which feeds HuBERT) gets the QuokkaiLab
    ringmod70 copy of the same 16 kHz narration, same sample count; the clean narration is then muxed onto the
    output with TBDub's own mux arguments. The TBDub code and every inference setting stay unchanged."""
    import subprocess
    import tempfile
    import threading
    import wave

    if not Path(W, ".ready_tbdub_student.json").exists():
        raise RuntimeError("Weights missing: run `python -m tbdub_test download --approve-spend` first")
    peak = [0.0]
    stop = threading.Event()

    def sample():  # nvidia-smi sees the subprocess's memory, including CUDA overhead
        while not stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.split()
                peak[0] = max(peak[0], float(out[0]))
            except Exception:  # noqa: BLE001
                pass
            stop.wait(0.5)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "host.mp4").write_bytes(video_mp4)
        (td / "narration.wav").write_bytes(wav)
        driving = td / "narration.wav"
        cond_info = {"audio_conditioning": audio_conditioning}
        if audio_conditioning == "ringmod70":
            from ltx25_test.quokka import make_cond
            with wave.open(str(td / "narration.wav"), "rb") as w:
                n, sr = w.getnframes(), w.getframerate()
            driving = td / "narration_ringmod70.wav"
            driving.write_bytes(make_cond({"wav": wav, "start": 0, "end": n, "before": 0, "tail": 0}))
            from scipy.io import wavfile  # the conditioning copy is a float32 WAV, which `wave` cannot read
            dsr, d = wavfile.read(str(driving))
            if dsr != sr or len(d) != n:
                raise RuntimeError(f"ringmod70 changed timing: {len(d)} samples @ {dsr} Hz vs {n} @ {sr} Hz")
            cond_info |= {"samples": n, "sample_rate": sr, "duration_s": round(n / sr, 4)}
        elif audio_conditioning != "none":
            raise ValueError(f"unknown audio_conditioning {audio_conditioning!r}")
        cmd = ["python", "inference.py", "--video", str(td / "host.mp4"), "--audio", str(driving),
               "--checkpoint-dir", W, "--dit-checkpoint", f"{W}/tbdub_student.safetensors",
               "--inference-mode", "student", "--num-student-steps", "2", "--sigma-shift", "1.0",
               "--motion-from-latents", "--seed", "42", "--cpu-offload",
               "--sample-name", "out", "--output-dir", str(td / "results")]
        th = threading.Thread(target=sample, daemon=True)
        th.start()
        t = time.time()
        p = subprocess.run(cmd, cwd=REPO_DIR, capture_output=True, text=True)
        run_s = time.time() - t
        stop.set()
        th.join(timeout=2)
        log = (p.stdout + p.stderr)[-6000:]
        print(log)
        out = td / "results" / "out_tbdub.mp4"
        if p.returncode != 0 or not out.exists():
            raise RuntimeError(f"TBDub failed (exit {p.returncode}):\n{log[-2000:]}")
        if driving != td / "narration.wav":
            # Same arguments as TBDub's save_video_with_audio, with the clean narration instead of the driving copy.
            clean = td / "results" / "out_clean.mp4"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-i", str(td / "narration.wav"),
                            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest", str(clean)],
                           check=True)
            out = clean
        data = out.read_bytes()
    return {"video_bytes": data, "metrics": {
        "inference_cli_s": round(run_s, 2), "container_boot_to_start_s": round(t - T0, 2),
        "container_total_s": round(time.time() - T0, 2), "peak_nvidia_smi_gb": round(peak[0] / 1024, 3),
        "cpu_offload": True, "mode": "student", "steps": 2, "repo_commit": COMMIT, **cond_info,
        "log_tail": log[-3000:]}}


# ----------------------------------------------------------------------------- local side (your PC only)
def _rate():
    from avatar_gpu.rates import load_rates
    return load_rates()


def _usd(seconds: float, gpu: str | None, cpu: float, mem_mib: int) -> float:
    r = _rate()
    g = r.gpu[gpu] if gpu else 0.0
    return seconds * (g + cpu * r.cpu_core + mem_mib / 1024 * r.mem_gib)


def _plan() -> dict:
    run = _usd(STARTUP_TIMEOUT_S + RUN_TIMEOUT_S, GPU, CPU, MEM_MIB)
    dl = _usd(DL_TIMEOUT_S, None, DL_CPU, DL_MEM_MIB)
    return {"gpu": GPU, "cpu": CPU, "memory_gib": MEM_MIB / 1024, "weights_gb": 15.27, "volume": "avatar-weights-tbdub",
            "hard_timeouts_s": {"download": DL_TIMEOUT_S, "startup": STARTUP_TIMEOUT_S, "run": RUN_TIMEOUT_S},
            "worst_case_usd": {"download": round(dl, 4), "run": round(run, 4), "total": round(dl + run, 4)},
            "budget_group": GROUP, "cap_usd": CAP_USD, "test_seconds": SECONDS}


def _ledger():
    from avatar_gpu.budget import BudgetLedger
    from avatar_gpu.modal_provider import default_data_dir
    data = default_data_dir()
    return BudgetLedger(data / "budget_ledger.json", {GROUP: CAP_USD}), data


def _guard(led) -> None:
    open_ = [e["id"] for e in led.summary()["entries"] if e["group"] == GROUP and e["status"] == "reserved"]
    if open_:
        raise SystemExit(f"REFUSED: open tbdub reservation(s) {open_}. Check the Modal dashboard, then "  # noqa: E501
                         f"`python -m avatar_gpu ledger settle --job-id <id> --actual <usd>`.")


def cmd_download(approve: bool) -> None:
    led, _ = _ledger()
    worst = _usd(DL_TIMEOUT_S, None, DL_CPU, DL_MEM_MIB)
    print(f"Download ~15.27 GB into 'avatar-weights-tbdub' (CPU only). Worst case ${worst:.4f}. "
          f"Remaining tbdub budget ${led.remaining(GROUP):.4f}.")
    if not approve:
        print("Dry run. Add --approve-spend.")
        return
    _guard(led)
    lid = led.reserve(GROUP, "weights:tbdub_student", worst)
    t = time.time()
    try:
        with modal.enable_output(), app.run():
            info = download.remote()
    except BaseException:
        led.finish(lid, min(worst, _usd(time.time() - t, None, DL_CPU, DL_MEM_MIB)), "settled", {"outcome": "failed"})
        raise
    led.finish(lid, _usd(time.time() - t, None, DL_CPU, DL_MEM_MIB), "finished", {"seconds": time.time() - t})
    print({k: v for k, v in info.items() if k != "files"})


def cmd_run(video: Path, audio: Path, approve: bool, force: bool, audio_conditioning: str = "none") -> tuple[Path, Path] | None:
    import hashlib
    import json

    from avatar_gpu import media
    led, data = _ledger()
    wav, asha, secs = media.prepare_audio(audio, SECONDS)
    ref, vsha, vinfo = media.prepare_reference_video(video, secs, None, None, max_side=1920)  # 25 fps, own size
    base = f"tbdub-student|{COMMIT}|{vsha}|{asha}"  # unchanged, so the baseline keeps its key (0caf3e99b3)
    variant = "tbdub-student" if audio_conditioning == "none" else f"tbdub-student-{audio_conditioning}"
    key = hashlib.sha256((base if audio_conditioning == "none" else f"{base}|{audio_conditioning}").encode()
                         ).hexdigest()[:10]
    report = data / "benchmarks" / f"{variant}_{key}.json"
    clip = data / "clips" / f"{variant}_{key}.mp4"
    worst = _usd(STARTUP_TIMEOUT_S + RUN_TIMEOUT_S, GPU, CPU, MEM_MIB)
    print(json.dumps({"inputs": {"video": str(video), "audio": str(audio), "seconds": secs, **vinfo},
                      "audio_conditioning": audio_conditioning, "key": key, "report": str(report),
                      "worst_case_usd": round(worst, 4), "remaining_usd": round(led.remaining(GROUP), 4)}, indent=2))
    if report.exists() and clip.is_file() and not force and json.loads(report.read_text()).get("status") == "ok":
        print(f"Already done with identical inputs: {report} (use --force to pay again)")
        return clip, report
    if not approve:
        print("Dry run. Add --approve-spend.")
        return
    _guard(led)
    lid = led.reserve(GROUP, f"{variant}@L4", worst, {"key": key})  # refuses if it would pass $0.50
    t = time.time()
    try:
        with modal.enable_output(), app.run():  # one blocking call; if this process dies the app and job stop
            res = dub.remote(ref, wav, audio_conditioning)
    except BaseException as e:
        spent = min(worst, _usd(time.time() - t, GPU, CPU, MEM_MIB))
        led.finish(lid, spent, "settled", {"outcome": f"failed: {type(e).__name__}", "note": "upper bound, wall time"})
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({"status": "failed", "error": f"{type(e).__name__}: {str(e)[:2000]}",
                                      "ledger_usd": round(spent, 4)}, indent=2))
        raise
    wall = time.time() - t
    m = res["metrics"]
    cost = _usd(m["container_total_s"] + 2, GPU, CPU, MEM_MIB)  # + scale-down window
    led.finish(lid, cost, "finished", {"container_s": m["container_total_s"]})
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(res["video_bytes"])
    out = media.probe_video(clip)
    label = "TBDub 1.1 Student (2 steps, cpu offload)" + (
        "" if audio_conditioning == "none" else f", {audio_conditioning} driving audio, clean narration muxed")
    r = {"status": "ok", "model": label, "gpu": GPU, "clip": str(clip), "audio_conditioning": audio_conditioning,
         "baseline_report": None if audio_conditioning == "none" else str(
             data / "benchmarks" / f"tbdub-student_{hashlib.sha256(base.encode()).hexdigest()[:10]}.json"),
         "output": out, "inputs": {"video": str(video), "audio": str(audio), "seconds": secs, **vinfo},
         "metrics": {k: v for k, v in m.items() if k != "log_tail"}, "client_wall_s": round(wall, 1),
         "estimated_cost_usd": round(cost, 4), "rates": _rate().source,
         "budget": {"group": GROUP, "remaining_usd": round(led.remaining(GROUP), 4)}, "log_tail": m["log_tail"]}
    report.write_text(json.dumps(r, indent=2))
    report.with_suffix(".md").write_text("\n".join([
        f"# {label} on L4 (real run)", "", "| Metric | Value |", "|---|---|",
        f"| Output | {out['width']}x{out['height']} @ {out['fps']} fps, {out['duration_s']:.2f} s, audio {out['has_audio']} |",
        f"| TBDub CLI time (preprocess + load + generate + write) | {m['inference_cli_s']} s |",
        f"| Billed container time (estimate) | {m['container_total_s']} s |",
        f"| Peak GPU memory (nvidia-smi) | {m['peak_nvidia_smi_gb']} GB |",
        f"| Estimated compute cost | ${cost:.4f} |", f"| Client wall time | {wall:.1f} s |", "",
        f"Rates: {_rate().source}. Excludes image build, weight download, volume storage.", ""]))
    print(report.with_suffix(".md").read_text())
    print(f"Saved {clip}")
    return clip, report


def main(argv=None) -> None:
    import argparse
    import json
    import sys
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    p = argparse.ArgumentParser(prog="python -m tbdub_test")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    d = sub.add_parser("download")
    d.add_argument("--approve-spend", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--video", required=True)
    r.add_argument("--audio", required=True)
    r.add_argument("--approve-spend", action="store_true")
    r.add_argument("--force", action="store_true")
    r.add_argument("--audio-conditioning", choices=["none", "ringmod70"], default="none",
                   help="experimental: ringmod70 copy drives HuBERT; clean narration is muxed (default: none)")
    a = p.parse_args(argv)
    if a.cmd == "plan":
        print(json.dumps(_plan(), indent=2))
    elif a.cmd == "download":
        cmd_download(a.approve_spend)
    else:
        cmd_run(Path(a.video), Path(a.audio), a.approve_spend, a.force, a.audio_conditioning)
