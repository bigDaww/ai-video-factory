"""Local side of the LTX-2.5 benchmark (your PC only). See ltx25_test/__init__.py for the command list.

Every remote call is spawned on a detached ephemeral Modal app and recorded in data/jobs/<call_id>.json with its
budget reservation, so it keeps running if this process or the PC dies and `resume` can collect it later.
Generated videos are also written to the Modal volume, so they can be collected even after Modal drops the call
result (7 days) at no compute cost.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import modal_ltx25 as M

GROUP, CAP_USD = "ltx25", 1.50  # proposed test limit for weights + export + GPU runs
MODEL = "ltx25-distilled-int8"
WIDTH, HEIGHT, FPS = 1280, 704, 24
POLL_S, HEARTBEAT_S, GRACE_S = 30, 60, 300
SPECS = {  # kind -> (gpu, cpu, memory limit MiB, startup s, timeout s)
    "download": (None, M.DL_CPU, M.DL_MEM, 0, M.DL_TIMEOUT_S),
    "export": (None, M.EX_CPU, M.EX_MEM, 0, M.EX_TIMEOUT_S),
    "generate": (M.GPU, M.GPU_CPU, M.GPU_MEM[1], M.GPU_STARTUP_S, M.GPU_TIMEOUT_S),
}


class UsageError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- shared helpers
def _data() -> Path:
    from avatar_gpu.modal_provider import default_data_dir
    d = default_data_dir()
    for sub in ("clips", "benchmarks", "jobs", "ltx25"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def _ledger():
    from avatar_gpu.budget import BudgetLedger
    return BudgetLedger(_data() / "budget_ledger.json", {GROUP: CAP_USD})


def _usd(kind: str, seconds: float, mem_mib: int | None = None) -> float:
    from avatar_gpu.rates import load_rates
    r = load_rates(_data())
    gpu, cpu, mem, _, _ = SPECS[kind]
    return seconds * ((r.gpu[gpu] if gpu else 0.0) + cpu * r.cpu_core + (mem_mib or mem) / 1024 * r.mem_gib)


def _worst(kind: str) -> float:
    _, _, _, startup, timeout = SPECS[kind]
    return _usd(kind, startup + timeout)


def _log():
    from avatar_gpu.jobs import progress_logger
    return progress_logger(_data())


def _store():
    from avatar_gpu.jobs import JobStore
    return JobStore(_data())


def _active() -> list[dict]:
    return [r for r in _store().active(_ledger()) if str(r.get("model", "")).startswith("ltx25-")]


def _guard() -> None:
    act = _active()
    if act:
        raise UsageError(f"Unfinished LTX job {act[-1]['job_id']} ({act[-1]['model']}). Collect it first: "
                         f"python -m ltx25_test resume")
    orphans = _store().orphan_reservations(_ledger(), GROUP)
    if orphans:
        raise UsageError(f"Open ltx25 reservation(s) with no job record: {[o['id'] for o in orphans]}. Check the "
                         "Modal dashboard, then `python -m avatar_gpu ledger settle --job-id <id> --actual <usd>`.")


def _ffmpeg() -> str:
    from avatar_gpu.media import find_ffmpeg
    return find_ffmpeg()


def _api_path() -> Path:
    return _data() / "ltx25" / Path(M.API_ON_VOLUME).name


def _read_volume(path: str) -> bytes | None:
    import modal
    try:
        return b"".join(modal.Volume.from_name(M.VOLUME_NAME).read_file(path))
    except Exception:  # noqa: BLE001  (missing file or missing volume)
        return None


# ----------------------------------------------------------------------------- inputs and workflow
def prepare_image(path: Path) -> tuple[bytes, dict]:
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = img.size
    buf = io.BytesIO()
    img.save(buf, "PNG")
    r, t = w / h, WIDTH / HEIGHT
    kept = min(r, t) / max(r, t)  # the workflow's ResizeImageMaskNode scales to cover, then crops the centre
    warn = []
    if kept < 0.9:
        warn.append(f"image is {w}x{h} (aspect {r:.2f}); the workflow centre-crops it to {WIDTH}x{HEIGHT} "
                    f"(aspect {t:.2f}) and keeps only {kept:.0%} of it. Use a 16:9 portrait to avoid cutting the head.")
    if w < WIDTH or h < HEIGHT:
        warn.append(f"image is smaller than {WIDTH}x{HEIGHT} and will be upscaled")
    return buf.getvalue(), {"path": str(path), "size": [w, h], "kept_after_crop": round(kept, 3), "warnings": warn}


def prepare_audio(path: Path, start: float, seconds: int) -> tuple[bytes, dict]:
    """Exactly `seconds` of the original track as 16-bit PCM WAV at its own sample rate, stereo.

    Whole seconds because the workflow's Split node rounds the duration to whole seconds. Stereo because the
    template notes mono often gives weak or no lip sync (a mono track is copied to both channels, unchanged).
    """
    import wave
    if not 8 <= seconds <= 10:
        raise UsageError("--seconds must be 8, 9 or 10 for this test")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "a.wav"
        p = subprocess.run([_ffmpeg(), "-hide_banner", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", str(seconds),
                            "-i", str(path), "-vn", "-ac", "2", "-c:a", "pcm_s16le", str(out)],
                           capture_output=True, text=True)
        if p.returncode != 0 or not out.exists():
            raise UsageError(f"Could not read audio {path}: {p.stderr[-500:]}")
        data = out.read_bytes()
    with wave.open(io.BytesIO(data), "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
    if abs(n / sr - seconds) > 0.01:
        raise UsageError(f"{path.name} has only {n / sr:.2f} s after --start {start}; need {seconds} s")
    src = subprocess.run([_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    line = next((ln.strip() for ln in src.splitlines() if "Audio:" in ln), "")
    return data, {"path": str(path), "start_s": start, "seconds": seconds, "sample_rate": sr, "channels_sent": 2,
                  "source_stream": line[:200]}


def load_api(path: Path | None) -> dict:
    p = Path(path) if path else _api_path()
    if not p.exists():
        raise UsageError(f"No API-format workflow at {p}. Run `python -m ltx25_test export-workflow --approve-spend`"
                         " (CPU only), or pass --api-workflow with a file from ComfyUI's Workflow -> Export (API).")
    return json.loads(p.read_text(encoding="utf-8"))


def patch_api(api: dict, stem: str, seed: int, seconds: int) -> tuple[dict, dict]:
    """Set this run's inputs on the exported template workflow. Nodes are found by class and title, as the
    template's own longform_lipsync.py does; anything ambiguous stops here, before any spending."""
    p = copy.deepcopy(api)

    def find(cls, title=None):
        return [k for k, n in p.items() if n.get("class_type") == cls
                and (title is None or (n.get("_meta") or {}).get("title") == title)]

    def one(cls, title=None):
        ids = find(cls, title)
        if len(ids) != 1:
            raise UsageError(f"Expected one {cls} node{f' titled {title!r}' if title else ''} in the API workflow, "
                             f"found {len(ids)}")
        return p[ids[0]]["inputs"]

    one("LoadImage")["image"] = f"{stem}.png"
    one("LoadAudio")["audio"] = f"{stem}.wav"
    one("PrimitiveInt", "chunk_index (set to increment)")["value"] = 0
    one("PrimitiveInt", "Width")["value"] = WIDTH  # replaces the link from the ResolutionSelector node
    one("PrimitiveInt", "height")["value"] = HEIGHT
    noise = find("RandomNoise")
    if not noise:
        raise UsageError("No RandomNoise node in the API workflow")
    for k in noise:
        p[k]["inputs"]["noise_seed"] = seed
    split, write = one("LTXLongformSplit"), one("LTXLongformWrite")
    if not isinstance(split.get("max_seconds"), int) or split["max_seconds"] < seconds:
        raise UsageError(f"Split max_seconds is {split.get('max_seconds')}; this test expects one chunk")
    fps = write.get("fps")
    if fps != FPS:
        raise UsageError(f"Write fps is {fps}, expected {FPS}")
    enh = one("PrimitiveBoolean", "Boolean (Enable Prompt Enhance)").get("value")
    prompt = one("PrimitiveStringMultiline", "Prompt").get("value")
    info = {"width": WIDTH, "height": HEIGHT, "fps": FPS, "seed": seed, "frames_generated": seconds * FPS + 1,
            "frames_kept": seconds * FPS, "split": {k: split.get(k) for k in ("target_seconds", "min_seconds",
                                                                              "max_seconds", "cut_mode")},
            "chunks": 1, "prompt_enhancer": enh, "prompt": prompt if isinstance(prompt, str) else "(linked)",
            "unet": [n["inputs"].get("unet_name") for n in p.values() if n.get("class_type") == "UNETLoader"],
            "text_encoders": [n["inputs"].get("clip_name") for n in p.values() if n.get("class_type") == "CLIPLoader"]}
    return p, info


# ----------------------------------------------------------------------------- submit / monitor / finish
def _submit(kind: str, fn_name: str, args: tuple, meta: dict, no_wait: bool) -> dict:
    import modal
    _guard()
    led, log = _ledger(), _log()
    worst = _worst(kind)
    lid = led.reserve(GROUP, f"{kind}:{MODEL}" if kind == "generate" else f"weights:{kind}" if kind == "download"
                      else f"{kind}:{MODEL}", worst, {k: v for k, v in meta.items() if isinstance(v, (str, int, float))})
    gpu, cpu, mem, startup, timeout = SPECS[kind]
    try:
        with modal.enable_output(), M.app.run(detach=True):  # detached: survives this process dying
            call = getattr(M, fn_name).spawn(*args)
            rec = {"job_id": call.object_id, "ledger_id": lid, "model": f"ltx25-{kind}", "kind": kind, "gpu": gpu,
                   "cpu": cpu, "mem_mib": mem, "startup_s": startup, "timeout_s": timeout, "worst_usd": worst,
                   "submitted_at": time.time(), "state": "submitted", "meta": meta}
            _store().save(rec)
            log.info(f"Submitted {kind} as {call.object_id} (ledger {lid}, worst case ${worst:.4f}). "
                     "If this window closes or the PC loses power, run: python -m ltx25_test resume")
            if no_wait:
                log.info("--no-wait: leaving it running on Modal. Collect it with: python -m ltx25_test resume")
                return {"status": "submitted", "job_id": call.object_id}
            return _wait_and_finish(rec)
    except BaseException as e:
        if led.entry(lid)["status"] == "reserved" and not any(r["ledger_id"] == lid for r in _store().all()):
            led.void(lid, f"submission failed before reaching Modal: {type(e).__name__}")
        raise


def _wait_and_finish(rec: dict) -> dict:
    import modal
    log = _log()
    call = modal.FunctionCall.from_id(rec["job_id"])
    deadline = rec["submitted_at"] + rec["startup_s"] + rec["timeout_s"] + GRACE_S
    seen: set = set()
    logs_ok, last_beat, res, err = True, 0.0, None, None
    while True:
        try:
            res = call.get(timeout=POLL_S)
            break
        except modal.exception.FunctionTimeoutError:  # subclass of modal's TimeoutError: catch first
            err = "hit the hard timeout and was stopped"
            break
        except (TimeoutError, modal.exception.TimeoutError):
            pass
        except Exception as e:  # noqa: BLE001  (remote error, expired result, cancelled)
            err = f"{type(e).__name__}: {str(e)[:3000]}"
            break
        if logs_ok:
            try:
                for e in call.logs.tail(entries=50):
                    msg = str(getattr(e, "message", e)).rstrip()
                    k = (str(getattr(e, "timestamp", "")), msg)
                    if msg and k not in seen:
                        seen.add(k)
                        log.info(f"  [remote] {msg[:400]}")
            except Exception as e:  # noqa: BLE001
                logs_ok = False
                log.info(f"  (remote log tail unavailable: {type(e).__name__}; status polling continues)")
        now = time.time()
        if now - last_beat >= HEARTBEAT_S:
            log.info(f"{rec['kind']} running, {int(now - rec['submitted_at'])} s since submission, client deadline in "
                     f"{int(deadline - now)} s")
            last_beat = now
        _store().update(rec["job_id"], state="running", last_checked=now)
        if now > deadline:
            call.cancel(terminate_containers=True)
            err = "client deadline exceeded; call cancelled"
            break
    return _finish(rec, res, err)


def _finish(rec: dict, res: dict | None, err: str | None) -> dict:
    led, log, store = _ledger(), _log(), _store()
    kind = rec["kind"]
    if res is None and kind == "generate":  # result lost (expired, client problem): the volume may still have it
        res = _result_from_volume(rec["meta"]["key"], rec["meta"]["stem"])
        if res is not None:
            log.info("Collected the render from the Modal volume (no compute used).")
    if res is None:
        spent = min(rec["worst_usd"], _usd(kind, time.time() - rec["submitted_at"]))
        led.finish(rec["ledger_id"], spent, "settled", {"outcome": f"failed: {err}"[:300],
                                                        "note": "upper bound from wall time; check Modal usage"})
        store.update(rec["job_id"], state="failed", error=err)
        if kind == "generate":
            _write_report(rec, {"status": "failed", "error": err, "ledger_usd": round(spent, 4)})
        log.info(f"{kind} FAILED: {err}")
        return {"status": "failed", "error": err}
    secs = float(res.get("container_total_s") or res.get("metrics", {}).get("container_total_s") or 0)
    gpu, cpu, mem, _, _ = SPECS[kind]
    low = _usd(kind, secs, M.GPU_MEM[0] if kind == "generate" else mem)
    high = _usd(kind, secs + 2)  # memory at its limit, plus the 2 s scale-down window
    led.finish(rec["ledger_id"], high, "finished", {"container_s": secs})
    store.update(rec["job_id"], state="succeeded")
    cost = {"low_usd": round(low, 4), "high_usd": round(high, 4), "container_s": secs}
    if kind == "download":
        info = {k: v for k, v in res.items() if k != "files"} | {"cost": cost}
        (_data() / "ltx25" / "download.json").write_text(json.dumps(res | {"cost": cost}, indent=2))
        log.info(f"Weights ready on volume {M.VOLUME_NAME}: {json.dumps(info)}")
        return {"status": "ok", **info}
    if kind == "export":
        _api_path().write_text(json.dumps(res["api"], indent=1), encoding="utf-8")
        _api_path().with_suffix(".meta.json").write_text(json.dumps(res["meta"] | {"cost": cost}, indent=1))
        log.info(f"API workflow saved: {_api_path()} ({res['meta']})")
        return {"status": "ok", "path": str(_api_path()), **res["meta"], "cost": cost}
    return _collect_render(rec, res, cost)


def _result_from_volume(key: str, stem: str) -> dict | None:
    raw = _read_volume(f"runs/{key}/result.json")
    video = _read_volume(f"runs/{key}/output/{stem}.mp4") if raw else None
    if not raw or not video:
        return None
    m = json.loads(raw)
    m["log_tail"] = (_read_volume(f"runs/{key}/comfy_log_tail.txt") or b"").decode("utf-8", "replace")
    m["collected_from_volume"] = True
    return {"video_bytes": video, "metrics": m}


def _paths(key: str, model: str = MODEL) -> tuple[Path, Path]:
    d = _data()
    return d / "clips" / f"{model}_{key}.mp4", d / "benchmarks" / f"{model}_{key}.json"


def _collect_render(rec: dict, res: dict, cost: dict) -> dict:
    from avatar_gpu.media import probe_video
    from avatar_gpu.rates import load_rates
    meta, m = rec["meta"], res["metrics"]
    clip, _ = _paths(meta["key"], meta.get("model", MODEL))
    clip.write_bytes(res["video_bytes"])
    out = probe_video(clip)
    fp = m.get("final_probe") or {}
    streams = fp.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    a = next((s for s in streams if s.get("codec_type") == "audio"), {})
    gen_s = m.get("comfy_prompt_executed_s") or m.get("render_wall_s")
    report = {
        "status": "ok", "model": meta.get("model_label",
                                          "LTX-2.5 22B distilled int8-convrot (template long-form FLF2V workflow)"),
        "gpu": M.GPU, "clip": str(clip), "output": out,
        "frames": {"video_frames": v.get("nb_read_packets"), "expected": meta["patch"]["frames_kept"],
                   "video_duration_s": v.get("duration"), "audio_duration_s": a.get("duration"),
                   "audio": {k: a.get(k) for k in ("codec_name", "sample_rate", "channels")}},
        "timing_s": {"comfy_boot": m.get("comfy_boot_s"), "workflow_execution": gen_s,
                     "render_wall": m.get("render_wall_s"), "container_total": m.get("container_total_s"),
                     "seconds_per_output_second": round(gen_s / meta["audio"]["seconds"], 2) if gen_s else None},
        "peak_vram_gb_nvidia_smi": m.get("peak_nvidia_smi_gb"), "cost": cost,
        "rates_source": load_rates(_data()).source, "job_id": rec["job_id"],
        "inputs": {"image": meta["image"], "audio": meta["audio"]}, "settings": meta["patch"],
        "versions": {"template_commit": M.TEMPLATE_COMMIT, "comfyui": M.COMFY_TAG, "api_workflow_sha256": meta["api_sha"]},
        "collected_from_volume": bool(m.get("collected_from_volume")),
        "log_tail": (m.get("log_tail") or "")[-4000:],
    }
    _write_report(rec, report)
    if rec["job_id"] != "volume":
        _store().update(rec["job_id"], clip=str(clip))
    return report


def _write_report(rec: dict, report: dict) -> None:
    _, path = _paths(rec["meta"]["key"], rec["meta"].get("model", MODEL))
    report = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), **report,
              "budget": {GROUP: {k: v for k, v in _ledger().summary()[GROUP].items()}}}
    path.write_text(json.dumps(report, indent=2))
    path.with_suffix(".md").write_text(_md(report), encoding="utf-8")
    print(_md(report))
    print(f"Report: {path}")


def _md(r: dict) -> str:
    if r.get("status") != "ok":
        return f"# LTX-2.5 on {M.GPU}: FAILED\n\n{r.get('error')}\n"
    o, f, t, c, s = r["output"], r["frames"], r["timing_s"], r["cost"], r["settings"]
    rows = [
        ("Output", f"{o['width']}x{o['height']} @ {o['fps']} fps, {o['duration_s']:.2f} s, audio {o['has_audio']}"),
        ("Video frames (expected)", f"{f['video_frames']} ({f['expected']})"),
        ("Audio stream", f"{f['audio'].get('codec_name')} {f['audio'].get('sample_rate')} Hz, "
                         f"{f['audio'].get('channels')} ch, {f['audio_duration_s']} s (original track, re-muxed)"),
        ("Workflow execution (load models + encode + sample + decode + write)", f"{t['workflow_execution']} s"),
        ("Seconds of compute per second of video", t["seconds_per_output_second"]),
        ("ComfyUI boot", f"{t['comfy_boot']} s"), ("Billed container time", f"{t['container_total']} s"),
        ("Peak GPU memory (nvidia-smi)", f"{r['peak_vram_gb_nvidia_smi']} GB"),
        ("Estimated cost", f"${c['low_usd']:.4f} - ${c['high_usd']:.4f}" if c.get("low_usd") is not None
                           else f"up to ${c['high_usd']:.4f}"),
        ("Seed / prompt enhancer", f"{s['seed']} / {s['prompt_enhancer']}"),
    ]
    return "\n".join([f"# {r['model']} on {M.GPU} (real run)", "", "| Metric | Value |", "|---|---|",
                      *[f"| {a} | {b} |" for a, b in rows], "",
                      f"Rates: {r['rates_source']}. Excludes image build, weight download and volume storage.",
                      f"Template {r['versions']['template_commit'][:12]}, ComfyUI {r['versions']['comfyui']}.", ""])


# ----------------------------------------------------------------------------- commands
def cmd_plan() -> dict:
    led = _ledger()
    worst = {k: round(_worst(k), 4) for k in SPECS}
    return {"gpu": M.GPU, "gpu_cpu": M.GPU_CPU, "gpu_memory_gib": {"request": M.GPU_MEM[0] / 1024, "limit": M.GPU_MEM[1] / 1024},
            "volume": M.VOLUME_NAME, "hf_secret": M.SECRET_NAME,
            "weights_gb": round(sum(s for _, _, s in M.FILES) / 1e9, 2), "files": [f"{r}/{p}" for r, p, _ in M.FILES],
            "resolution": f"{WIDTH}x{HEIGHT} @ {FPS} fps", "template_commit": M.TEMPLATE_COMMIT, "comfyui": M.COMFY_TAG,
            "hard_timeouts_s": {k: {"startup": v[3], "run": v[4]} for k, v in SPECS.items()},
            "worst_case_usd": worst | {"all_three": round(sum(worst.values()), 4)},
            "budget": led.summary()[GROUP], "retries": 0, "min_containers": 0, "server_left_running": False,
            "api_workflow_cached": _api_path().exists()}


def cmd_download(approve: bool, no_wait: bool) -> dict:
    p = cmd_plan()
    print(f"Download {p['weights_gb']} GB into '{M.VOLUME_NAME}' (CPU only, official repos, skip-if-present). "
          f"Worst case ${p['worst_case_usd']['download']:.4f}; ltx25 budget remaining ${p['budget']['remaining']:.4f}.")
    if not approve:
        print("Dry run. Add --approve-spend.")
        return {"status": "dry_run"}
    return _submit("download", "download", (), {}, no_wait)


def cmd_export(approve: bool, no_wait: bool) -> dict:
    print(f"Export the template workflow to API format with ComfyUI {M.COMFY_TAG}'s frontend (CPU only). "
          f"Worst case ${_worst('export'):.4f}.")
    if not approve:
        print("Dry run. Add --approve-spend.")
        return {"status": "dry_run"}
    return _submit("export", "export_workflow", (), {}, no_wait)


def cmd_run(a) -> dict:
    image, audio = Path(a.image), Path(a.audio)
    for f in (image, audio):
        if not f.exists():
            raise UsageError(f"Not found: {f}")
    api = load_api(a.api_workflow)
    api_sha = hashlib.sha256(json.dumps(api, sort_keys=True).encode()).hexdigest()
    png, iinfo = prepare_image(image)
    wav, ainfo = prepare_audio(audio, a.start, a.seconds)
    key = hashlib.sha256("|".join([M.TEMPLATE_COMMIT, M.COMFY_TAG, api_sha, hashlib.sha256(png).hexdigest(),
                                   hashlib.sha256(wav).hexdigest(), str(a.seed), f"{WIDTH}x{HEIGHT}"]).encode()
                         ).hexdigest()[:10]
    stem = f"ltx25_{key}"
    prompt, pinfo = patch_api(api, stem, a.seed, a.seconds)
    for w in iinfo["warnings"]:
        print(f"WARNING: {w}")
    led = _ledger()
    print(json.dumps({"key": key, "image": iinfo, "audio": ainfo, "settings": pinfo,
                      "worst_case_usd": round(_worst("generate"), 4),
                      "ltx25_remaining_usd": led.summary()[GROUP]["remaining"]}, indent=2))
    clip, report = _paths(key)
    if report.exists() and not a.force and json.loads(report.read_text()).get("status") == "ok":
        print(f"Already done with identical inputs: {report} (use --force to pay again)")
        return {"status": "cached", "report": str(report)}
    meta = {"key": key, "stem": stem, "image": iinfo, "audio": ainfo, "patch": pinfo, "api_sha": api_sha[:16]}
    found = _result_from_volume(key, stem)
    if found and not a.force:  # rendered earlier but never collected (e.g. lost job file): free to collect
        print("This render already exists on the Modal volume; collecting it without running anything.")
        rec = {"job_id": "volume", "kind": "generate", "meta": meta}
        secs = float(found["metrics"].get("container_total_s") or 0)
        return _collect_render(rec, found, {"low_usd": None, "high_usd": round(_usd("generate", secs + 2), 4),
                                            "container_s": secs, "note": "already billed by the earlier run"})
    if not a.approve_spend:
        print("Dry run. Add --approve-spend to start the GPU job.")
        return {"status": "dry_run"}
    if not _read_volume(M.READY):
        raise UsageError("Weights are not on the volume yet: python -m ltx25_test download --approve-spend")
    return _submit("generate", "generate", (prompt, png, wav, key, stem), meta, a.no_wait)


def cmd_run_quokka(a) -> dict:
    """Experimental QuokkaiLab-style variant (ltx25_test/quokka.py). Same weights, volume, budget and job handling;
    the original template workflow and `run` are unchanged."""
    from . import quokka as Q
    image, audio = Path(a.image), Path(a.audio)
    for f in (image, audio):
        if not f.exists():
            raise UsageError(f"Not found: {f}")
    if not 1.0 <= a.window <= 6.0:
        raise UsageError("--window must be between 1 and 6 seconds")
    png, iinfo = prepare_image(image)
    try:
        placed = Q.place_speech(_ffmpeg(), audio, a.start, a.window)
    except Q.AudioError as e:
        raise UsageError(str(e)) from None
    text = Q.positive_prompt(a.say)
    seed, s1 = a.seed, a.stage1_sampler
    cond_sha = hashlib.sha256(placed["cond"]["wav"]).hexdigest()
    key = hashlib.sha256("|".join(["quokka-v1", M.COMFY_TAG, hashlib.sha256(png).hexdigest(), cond_sha,
                                   hashlib.sha256(placed["clean_wav"]).hexdigest(), text, str(seed), s1,
                                   str(placed["frames"])]).encode()).hexdigest()[:10]
    stem = f"ltx25q_{key}"
    prompt = Q.build_prompt(stem, placed["frames"], placed["trim_s"], placed["seconds_kept"], text, seed, s1)
    api_sha = hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest()
    pinfo = {"variant": "quokkailab-port-v1", "width": WIDTH, "height": HEIGHT, "stage1_size": [Q.W1, Q.H1],
             "fps": Q.FPS, "seed": seed, "frames_generated": placed["frames"],
             "frames_kept": placed["seconds_kept"] * Q.FPS, "stage1": {"sampler": s1, "steps": 8, "cfg": 1.0},
             "stage2": {"sampler": "euler", "steps": 3, "cfg": 1.0, "sigmas": Q.STAGE2_SIGMAS},
             "image_conditioning": "LTXVImgToVideoInplace 0.7, both stages, no end guide",
             "audio": "ringmod70 mono copy, frozen latent (SolidMask 0) in both stages; clean stereo muxed",
             "prompt_enhancer": False, "prompt": text, "negative": Q.NEGATIVE, "unet": Q.UNET, "text_encoder": Q.CLIP}
    for w in iinfo["warnings"]:
        print(f"WARNING: {w}")
    print(json.dumps({"key": key, "image": iinfo, "audio": placed["info"], "settings": pinfo,
                      "worst_case_usd": round(_worst("generate"), 4),
                      "ltx25_remaining_usd": _ledger().summary()[GROUP]["remaining"]}, indent=2))
    model = "ltx25-quokka-int8"
    _, report = _paths(key, model)
    if report.exists() and not a.force and json.loads(report.read_text()).get("status") == "ok":
        print(f"Already done with identical inputs: {report} (use --force to pay again)")
        return {"status": "cached", "report": str(report)}
    meta = {"key": key, "stem": stem, "model": model, "image": iinfo,
            "audio": placed["info"] | {"seconds": placed["seconds_kept"]}, "patch": pinfo, "api_sha": api_sha[:16],
            "model_label": "LTX-2.5 22B distilled int8-convrot (experimental QuokkaiLab-style two-stage workflow)"}
    (_data() / "ltx25" / f"{stem}.api.json").write_text(json.dumps(prompt, indent=1), encoding="utf-8")
    found = _result_from_volume(key, stem)
    if found and not a.force:
        print("This render already exists on the Modal volume; collecting it without running anything.")
        secs = float(found["metrics"].get("container_total_s") or 0)
        return _collect_render({"job_id": "volume", "kind": "generate", "meta": meta}, found,
                               {"low_usd": None, "high_usd": round(_usd("generate", secs + 2), 4),
                                "container_s": secs, "note": "already billed by the earlier run"})
    if not a.approve_spend:
        print("Dry run. Add --approve-spend to start the GPU job.")
        return {"status": "dry_run"}
    if not _read_volume(M.READY):
        raise UsageError("Weights are not on the volume yet: python -m ltx25_test download --approve-spend")
    return _submit("generate", "generate", (prompt, png, placed["clean_wav"], key, stem, placed["cond"]), meta,
                   a.no_wait)


def cmd_resume(job_id: str | None) -> dict:
    act = _active()
    if job_id:
        act = [r for r in act if r["job_id"] == job_id]
    if not act:
        print("No unfinished LTX jobs.")
        return {"status": "nothing_to_resume"}
    rec = act[-1]
    _log().info(f"Reconnecting to {rec['job_id']} ({rec['kind']}), submitted {int(time.time() - rec['submitted_at'])} s ago.")
    return _wait_and_finish(rec)


def cmd_cancel(job_id: str) -> dict:
    import modal
    rec = next((r for r in _active() if r["job_id"] == job_id), None)
    if rec is None:
        raise UsageError(f"{job_id} is not an unfinished LTX job")
    modal.FunctionCall.from_id(job_id).cancel(terminate_containers=True)
    return _finish(rec, None, "cancelled by user")


def cmd_status() -> dict:
    ready = _read_volume(M.READY)
    return {"budget": _ledger().summary()[GROUP], "unfinished_jobs": [
        {k: r.get(k) for k in ("job_id", "kind", "state", "submitted_at")} for r in _active()],
        "weights_ready": bool(ready), "api_workflow": str(_api_path()) if _api_path().exists() else None}


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    p = argparse.ArgumentParser(prog="python -m ltx25_test", description="LTX-2.5 avatar benchmark on Modal")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="settings and worst-case costs (no network)")
    sub.add_parser("status", help="budget, unfinished jobs, weights and workflow state")
    for name in ("download", "export-workflow"):
        s = sub.add_parser(name)
        s.add_argument("--approve-spend", action="store_true")
        s.add_argument("--no-wait", action="store_true", help="submit, then exit; collect with `resume`")
    r = sub.add_parser("run", help="one 8-10 s render on an L40S")
    r.add_argument("--image", required=True, help="one reference image (16:9 recommended)")
    r.add_argument("--audio", required=True, help="existing narration, e.g. an ElevenLabs mp3")
    r.add_argument("--start", type=float, default=0.0, help="where to start in the audio (seconds)")
    r.add_argument("--seconds", type=int, default=9, choices=[8, 9, 10])
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--api-workflow", help="API-format export of the template workflow (default: the exported one)")
    r.add_argument("--approve-spend", action="store_true")
    r.add_argument("--no-wait", action="store_true", help="submit, then exit; collect with `resume`")
    r.add_argument("--force", action="store_true", help="run again even if this exact input was rendered")
    q = sub.add_parser("run-quokka", help="experimental QuokkaiLab-style two-stage lip-sync render (<= 4 s)")
    q.add_argument("--image", required=True)
    q.add_argument("--audio", required=True)
    q.add_argument("--start", type=float, default=0.0, help="start of the speech window (seconds)")
    q.add_argument("--window", type=float, default=3.0, help="speech window length; trimmed speech must fit 4.04 s")
    q.add_argument("--say", help="exact spoken words, quoted in the prompt as the QuokkaiLab example does")
    q.add_argument("--seed", type=int, default=42)
    q.add_argument("--stage1-sampler", choices=["euler_ancestral", "euler"], default="euler_ancestral",
                   help="QuokkaiLab uses euler_ancestral; the HF discussion #44 recipe uses euler")
    q.add_argument("--approve-spend", action="store_true")
    q.add_argument("--no-wait", action="store_true")
    q.add_argument("--force", action="store_true")
    rs = sub.add_parser("resume", help="reconnect to an unfinished job (after a crash or --no-wait)")
    rs.add_argument("--job-id")
    c = sub.add_parser("cancel", help="stop an unfinished job")
    c.add_argument("--job-id", required=True)
    a = p.parse_args(argv)
    try:
        if a.cmd == "plan":
            out = cmd_plan()
        elif a.cmd == "status":
            out = cmd_status()
        elif a.cmd == "download":
            out = cmd_download(a.approve_spend, a.no_wait)
        elif a.cmd == "export-workflow":
            out = cmd_export(a.approve_spend, a.no_wait)
        elif a.cmd == "run":
            out = cmd_run(a)
        elif a.cmd == "run-quokka":
            out = cmd_run_quokka(a)
        elif a.cmd == "resume":
            out = cmd_resume(a.job_id)
        else:
            out = cmd_cancel(a.job_id)
    except UsageError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    if a.cmd in ("plan", "status"):
        print(json.dumps(out, indent=2))
    return 0 if out.get("status") not in ("failed",) else 1
