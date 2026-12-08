"""Benchmark orchestration: one explicit, budgeted GPU run per call. No loops over jobs, no automatic retries.

Monitoring happens inside this one Python process: it long-polls the Modal FunctionCall (`get(timeout=...)`),
so nothing outside needs to poll. Progress goes to data/logs/monitor.log as it happens. Every submitted call is
recorded in data/jobs/, and before submitting anything `run_benchmark` reconnects to an unfinished job instead of
starting a second GPU job. `resume_job` does the same for a session that was interrupted.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import media
from .budget import BudgetExceeded
from .jobs import JobStore, progress_logger
from .modal_provider import ModalAvatarProvider, default_data_dir
from .provider import GenerationRequest, HostAsset, JobHandle
from .registry import (CODE_REVISION, IT_RESOLUTIONS, MODELS, MUSETALK_MAX_SIDE, PAUSED, WEIGHTS_GB,
                       run_timeout_for)

POLL_S = 30  # each status check waits up to this long on Modal's side, so the loop is not busy
HEARTBEAT_S = 60  # how often "still running" is written to the log
CLIENT_GRACE_S = 300  # beyond the hard timeouts, before the client cancels the call itself


def build_request(model_key: str, image: Path | None, audio: Path, seconds: float, seed: int, prompt: str | None,
                  allow_short: bool, provider: ModalAvatarProvider | None = None, *, video: Path | None = None,
                  resolution: str | None = None, anchor: str = "center") -> GenerationRequest:
    wav, sha, dur = media.prepare_audio(audio, seconds, allow_short=allow_short)
    if video is None:
        if image is None:
            raise media.MediaError("Give --image, --video or --host-library")
        return GenerationRequest(model_key=model_key, host=media.prepare_host(image), audio_wav_16k=wav,
                                 audio_sha256=sha, audio_seconds=dur, seed=seed, prompt=prompt)
    if model_key.startswith("musetalk"):  # keep the reference's own resolution and framing
        data, vsha, vinfo = media.prepare_reference_video(video, dur, None, None, max_side=MUSETALK_MAX_SIDE)
        p = vinfo["prepared"]
        host = HostAsset(path=Path(video), sha256=vsha, width=p["width"], height=p["height"], png_bytes=b"")
        return GenerationRequest(model_key=model_key, host=host, audio_wav_16k=wav, audio_sha256=sha,
                                 audio_seconds=dur, seed=seed, prompt=None, cond_video=data,
                                 options={"reference": vinfo, "batch_size": 16})
    if not model_key.startswith("infinitetalk"):
        raise media.MediaError("Reference videos are supported by InfiniteTalk and MuseTalk only")
    r = IT_RESOLUTIONS[resolution or "480"]
    data, vsha, vinfo = media.prepare_reference_video(video, dur, r["width"], r["height"], anchor)
    host = HostAsset(path=Path(video), sha256=vsha, width=r["width"], height=r["height"], png_bytes=b"")
    return GenerationRequest(model_key=model_key, host=host, audio_wav_16k=wav, audio_sha256=sha, audio_seconds=dur,
                             seed=seed, prompt=prompt, cond_video=data,
                             options={"size": r["size"], "resolution": resolution or "480", "anchor": anchor,
                                      "reference": vinfo})


def plan(model_key: str, data_dir: Path, gpu: str | None = None, resolution: str | None = None) -> dict:
    """Everything that can be said before spending anything. Does not touch the network."""
    if model_key.startswith("infinitetalk"):
        resolution = resolution or "480"
    elif resolution:
        raise ValueError("--resolution applies to InfiniteTalk only (FlashHead is fixed at 512x512)")
    p = ModalAvatarProvider(model_key, data_dir=data_dir, gpu=gpu, mode="ephemeral",
                            run_timeout_s=run_timeout_for(model_key, resolution))
    s = p.spec
    ledger = p.ledger
    est = p.estimate_cost()
    out = IT_RESOLUTIONS.get(resolution or "")
    size = (f"{out['width']}x{out['height']} @ 25 fps" if out else
            f"same as the reference (long side <= {MUSETALK_MAX_SIDE}) @ 25 fps" if model_key.startswith("musetalk")
            else "512x512 @ 25 fps")
    return {
        "model": s.key, "gpu": p.gpu, "gpu_rate_usd_per_s": p.rates.gpu[p.gpu.split(":")[0]],
        "cpu_cores": s.cpu_cores, "memory_gib": s.mem_mib / 1024, "paused": PAUSED.get(s.key),
        "resolution": resolution, "output_size": size,
        "weights_gb": WEIGHTS_GB.get(s.weights_key), "weights_volume": s.weights_volume,
        "hard_timeouts_s": {"startup": p.startup_timeout_s, "run": p.run_timeout_s},
        "worst_case_usd": est.worst_case_usd, "expected_usd": est.expected_usd, "expected_basis": est.basis,
        "budget_group": s.budget_group, "group_cap_usd": ledger.caps[s.budget_group],
        "group_remaining_usd": round(ledger.remaining(s.budget_group), 4),
        "within_budget": est.worst_case_usd <= ledger.remaining(s.budget_group) + 1e-9,
        "rates_source": p.rates.source, "retries": 0, "min_containers": 0, "persistent_warm_gpu": False,
    }


def _report_path(data_dir: Path, model_key: str, cache_key: str) -> Path:
    return data_dir / "benchmarks" / f"{model_key}_{cache_key[:10]}.json"


def run_benchmark(model_key: str, image: Path | None, audio: Path, *, seconds: float = 10.0, seed: int = 42,
                  prompt: str | None = None, gpu: str | None = None, data_dir: Path | None = None,
                  approve_spend: bool = False, force: bool = False, allow_short: bool = False,
                  video: Path | None = None, resolution: str | None = None, anchor: str = "center",
                  host_library: Path | None = None) -> dict:
    data_dir = Path(data_dir or default_data_dir())
    if host_library is not None:
        from .host_library import select_reference
        video = select_reference(host_library, media.prepare_audio(audio, seconds, allow_short=allow_short)[2])
        print(f"Host library {host_library}: selected reference {video.name}")
    if model_key.startswith("infinitetalk"):
        resolution = resolution or "480"
    info = plan(model_key, data_dir, gpu, resolution)
    req = build_request(model_key, image, audio, seconds, seed, prompt, allow_short, video=video,
                        resolution=resolution, anchor=anchor)
    for w in req.host.warnings:
        print(f"warning: {w}")
    (data_dir / "benchmarks").mkdir(parents=True, exist_ok=True)
    provider = ModalAvatarProvider(model_key, data_dir=data_dir, gpu=gpu, mode="ephemeral",
                                   run_timeout_s=run_timeout_for(model_key, resolution))
    key = req.cache_key(f"{CODE_REVISION}|{model_key}|{provider.gpu}")
    report_path = _report_path(data_dir, model_key, key)
    if report_path.exists() and not force:
        print(f"Already benchmarked with identical inputs: {report_path}. Not spending again (use --force).")
        return json.loads(report_path.read_text())

    print(json.dumps(info, indent=2))
    if not approve_spend:
        if not info["within_budget"]:
            raise BudgetExceeded(f"Worst case ${info['worst_case_usd']:.3f} exceeds remaining "
                                 f"${info['group_remaining_usd']:.3f} in group '{info['budget_group']}'.")
        print("\nDry run only. Re-run with --approve-spend to launch this GPU job.")
        return {"status": "dry_run", "plan": info}
    if model_key in PAUSED:
        raise RuntimeError(f"{model_key} is paused ({PAUSED[model_key]}). Remove it from registry.PAUSED to run it.")

    # Never start a second GPU job while one for this model is unfinished: reconnect to it instead.
    store = JobStore(data_dir)
    active = store.active(provider.ledger, model_key)
    if active:
        rec = active[-1]
        progress_logger(data_dir).info(
            f"Unfinished job {rec['job_id']} (submitted {time.strftime('%H:%M:%S', time.localtime(rec['submitted_at']))}) "
            f"found for {model_key}; reconnecting to it instead of submitting a new GPU job.")
        return resume_job(rec["job_id"], data_dir=data_dir)
    orphans = store.orphan_reservations(provider.ledger, MODELS[model_key].budget_group)
    if orphans:
        raise RuntimeError(f"Ledger has open GPU reservation(s) with no job record: {[o['id'] for o in orphans]}. "
                           "Check the Modal dashboard, then settle them with `ledger settle` before submitting.")
    if not info["within_budget"]:
        raise BudgetExceeded(f"Worst case ${info['worst_case_usd']:.3f} exceeds remaining "
                             f"${info['group_remaining_usd']:.3f} in group '{info['budget_group']}'.")

    avail = provider.check_availability()
    if not avail.available:
        raise RuntimeError(avail.reason)

    base = {"model": model_key, "gpu": provider.gpu, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "code_revision": CODE_REVISION, "rates_source": provider.rates.source,
            "inputs": {"image": str(image) if image else None, "video": str(video) if video else None,
                       "audio": str(audio),
                       "host_sha256": req.host.sha256[:16], "host_size": [req.host.width, req.host.height],
                       "audio_sha256": req.audio_sha256[:16], "audio_seconds": round(req.audio_seconds, 3),
                       "seed": seed, "prompt": prompt,
                       "options": {k: v for k, v in req.options.items()}}, "plan": info}
    log = progress_logger(data_dir)
    with provider:  # ephemeral app, detached: survives this process dying
        handle = provider.submit_generation(req)
        store.update(handle.job_id, report_path=str(report_path), report_base=base)
        if host_library is not None and not handle.job_id.startswith("cache:"):
            from .host_library import record_use
            record_use(host_library, Path(video))
        log.info(f"Submitted {model_key} on {provider.gpu} as {handle.job_id} (ledger {handle.ledger_id}, "
                 f"worst case ${provider.worst_case_usd():.4f}). If this process stops, run: "
                 f"python -m avatar_gpu resume")
        return _monitor_and_finish(provider, store, handle, log)


def resume_job(job_id: str | None = None, *, data_dir: Path | None = None) -> dict:
    """Reconnect to a submitted call (default: the newest unfinished one) and see it through. Never resubmits."""
    data_dir = Path(data_dir or default_data_dir())
    store = JobStore(data_dir)
    log = progress_logger(data_dir)
    if job_id is None:
        from .budget import BudgetLedger
        active = store.active(BudgetLedger(data_dir / "budget_ledger.json"))
        if not active:
            log.info("No unfinished jobs to resume.")
            return {"status": "nothing_to_resume"}
        job_id = active[-1]["job_id"]
    rec = store.load(job_id)
    provider = ModalAvatarProvider(rec["model"], data_dir=data_dir, gpu=rec.get("gpu"), mode="ephemeral",
                                   run_timeout_s=rec.get("run_timeout_s"))
    entry = provider.ledger.entry(rec["ledger_id"])
    if entry is None or entry["status"] != "reserved":
        log.info(f"Job {job_id} is already settled in the ledger ({entry and entry['status']}); nothing to do.")
        rp = Path(rec.get("report_path") or _report_path(data_dir, rec["model"], rec["cache_key"]))
        return json.loads(rp.read_text()) if rp.exists() else {"status": rec.get("state", "unknown")}
    log.info(f"Reconnecting to {job_id} ({rec['model']} on {rec.get('gpu')}), submitted "
             f"{int(time.time() - rec['submitted_at'])} s ago.")
    return _monitor_and_finish(provider, store, provider.handle_from_record(rec), log)


def _monitor_and_finish(provider: ModalAvatarProvider, store: JobStore, handle: JobHandle, log) -> dict:
    rec = store.load(handle.job_id)
    spec = provider.spec
    data_dir = provider.data_dir
    report_path = Path(rec.get("report_path") or _report_path(data_dir, spec.key, handle.cache_key))
    report = _base_report(provider, rec)
    report["job_id"] = handle.job_id
    deadline = handle.submitted_at + provider.startup_timeout_s + provider.run_timeout_s + CLIENT_GRACE_S
    seen: set = set()
    logs_ok = True
    last_state, last_beat, last_sched = "", 0.0, None
    while True:
        st = provider.get_status(handle, wait_s=max(1.0, min(POLL_S, deadline - time.time())))
        now = time.time()
        if st.state == "running":
            sched = provider.scheduling(handle)
            if sched is not None and sched != last_sched:
                where = (f"assigned to container {sched['task_id']}" if sched["task_id"]
                         else "queued on Modal, waiting for a GPU container (not billed while queued)")
                log.info(f"  modal: input {sched['input_status']}, {where}")
                store.update(handle.job_id, scheduling=sched)
                last_sched = sched
        if logs_ok:
            try:
                for line in provider.remote_log_lines(handle, seen):
                    log.info(f"  [remote] {line}")
            except Exception as e:  # noqa: BLE001  (log tailing is optional; never let it break monitoring)
                logs_ok = False
                log.info(f"  (remote log tail unavailable: {type(e).__name__}; status polling continues)")
        if st.state != last_state or now - last_beat >= HEARTBEAT_S:
            log.info(f"status={st.state} elapsed={int(now - handle.submitted_at)}s "
                     f"client_deadline_in={int(deadline - now)}s {st.detail}".rstrip())
            last_state, last_beat = st.state, now
        store.update(handle.job_id, state=st.state if st.state != "succeeded" else "collecting", last_checked=now)
        if st.state in ("succeeded", "failed", "cancelled"):
            break
        if now > deadline:
            provider.cancel_job(handle)
            store.update(handle.job_id, state="cancelled")
            report.update(status="failed", error="client deadline exceeded; job cancelled")
            return _write_report(provider, report_path, report, log)

    if st.state == "succeeded":
        _collect_success(provider, store, handle, report)
    else:
        report.update(status="failed", error=st.detail)
        try:
            provider.download_result(handle)  # settles the ledger with an estimate and raises the real error
        except Exception as e:  # noqa: BLE001
            report["error_detail"] = f"{type(e).__name__}: {str(e)[:500]}"
        store.update(handle.job_id, state=st.state)
    return _write_report(provider, report_path, report, log)


def _base_report(provider: ModalAvatarProvider, rec: dict) -> dict:
    return dict(rec.get("report_base") or {
        "model": provider.spec.key, "gpu": provider.gpu, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "code_revision": CODE_REVISION, "rates_source": provider.rates.source,
        "inputs": {"note": "job submitted before inputs were recorded in the job file"}})


def _collect_success(provider: ModalAvatarProvider, store: JobStore, handle: JobHandle, report: dict) -> None:
    """Write the clip (download_result also replaces the ledger reservation with the measured cost)."""
    clip = provider.download_result(handle, provider.data_dir / "clips")
    m = clip.metrics
    report.update({
        "status": "ok",
        "startup_s": {"container_boot_to_ready_s": m.get("container_boot_to_ready_s"),
                      "model_load_s": m.get("model_load_s") or m.get("pipeline_init_s"),
                      "import_s": m.get("import_s")},
        "inference_s": m["inference_s"],
        "effective_gen_fps": m.get("effective_gen_fps"), "realtime_factor": m.get("realtime_factor"),
        "peak_vram_gb": {"torch_allocated": m["peak_allocated_gb"], "torch_reserved": m["peak_reserved_gb"],
                         "nvidia_smi": m.get("peak_nvidia_smi_gb")},
        "output": {"path": str(clip.path), **m["output"]},
        "cost": m["cost"], "client_wall_s": m["client_wall_s"], "unbilled_overhead_s": m["unbilled_overhead_s"],
        "runner_metrics": {k: v for k, v in m.items() if k not in ("cost", "output")},
    })
    store.update(handle.job_id, state="succeeded", clip=str(clip.path))


def recover_job(job_id: str, *, data_dir: Path | None = None, approve_spend: bool = False) -> dict:
    """Collect a GPU call that finished on Modal but whose result could not be unpickled locally.

    Runs one short CPU-only Modal function (no GPU) that reads the stored result and returns plain types.
    The generation is never repeated. Modal keeps results for 7 days after the call finished.
    """
    from . import modal_app
    data_dir = Path(data_dir or default_data_dir())
    store = JobStore(data_dir)
    log = progress_logger(data_dir)
    rec = store.load(job_id)
    provider = ModalAvatarProvider(rec["model"], data_dir=data_dir, gpu=rec.get("gpu"), mode="ephemeral",
                                   run_timeout_s=rec.get("run_timeout_s"))
    report_path = Path(rec.get("report_path") or _report_path(data_dir, rec["model"], rec["cache_key"]))
    if rec.get("state") == "succeeded" and report_path.exists():
        log.info(f"{job_id} was already recovered: {report_path}")
        return json.loads(report_path.read_text())
    r = provider.rates
    rate = modal_app.RECOVER_CPU * r.cpu_core + (modal_app.RECOVER_MEM_MIB / 1024) * r.mem_gib
    worst = modal_app.RECOVER_TIMEOUT_S * rate
    log.info(f"Recover {job_id}: one CPU-only Modal function (no GPU), worst case ${worst:.4f}.")
    if not approve_spend:
        log.info("Dry run. Re-run with --approve-spend.")
        return {"status": "dry_run", "worst_case_usd": worst}
    lid = provider.ledger.reserve(provider.spec.budget_group, f"recover:{job_id}", worst)
    t0 = time.time()
    import modal
    try:
        with modal.enable_output(), modal_app.app.run():
            res = modal_app.fetch_call_result.remote(job_id)
    except Exception:
        provider.ledger.finish(lid, min(worst, (time.time() - t0) * rate), "settled", {"outcome": "failed"})
        raise
    provider.ledger.finish(lid, min(worst, (time.time() - t0) * rate), "finished", {"seconds": time.time() - t0})
    log.info(f"Recovered result of {job_id} ({len(res['video_bytes'])} bytes of video) in {time.time() - t0:.1f} s.")

    handle = provider.handle_from_record(rec)
    provider._results[job_id] = res
    report = _base_report(provider, rec)
    report["job_id"] = job_id
    _collect_success(provider, store, handle, report)
    # client wall time is measured from submission, so it is meaningless for a result collected later
    report.update(client_wall_s=None, unbilled_overhead_s=None,
                  recovered=f"collected after the original session failed to unpickle the result")
    return _write_report(provider, report_path, report, log)


def _write_report(provider: ModalAvatarProvider, report_path: Path, report: dict, log) -> dict:
    sub = report.get("created")
    report["ledger"] = {g: v for g, v in provider.ledger.summary().items() if g != "entries"}
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    report.setdefault("created", sub)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    report_path.with_suffix(".md").write_text(render_md(report))
    log.info(f"Report written: {report_path}")
    for line in render_md(report).splitlines():
        log.info(line)
    return report


def render_md(r: dict) -> str:
    if r.get("status") != "ok":
        return f"# {r['model']} on {r['gpu']}: FAILED\n\n{r.get('error')}\n{r.get('error_detail', '')}\n"
    o, c, v, s = r["output"], r["cost"], r["peak_vram_gb"], r["startup_s"]
    return "\n".join([
        f"# Benchmark: {r['model']} on {r['gpu']}",
        "",
        "| Metric | Value |", "|---|---|",
        f"| Output resolution | {o['width']}x{o['height']} @ {o['fps']} fps, {o['duration_s']:.2f} s ({o['bytes']/1e6:.1f} MB) |",
        f"| Input audio | {r.get('inputs', {}).get('audio_seconds', 'n/a')} s |",
        f"| Inference time | {r['inference_s']} s |",
        f"| Inference speed | {r.get('effective_gen_fps')} frames/s (real-time factor {r.get('realtime_factor')}) |",
        f"| Startup: container boot to ready | {s['container_boot_to_ready_s']} s |",
        f"| Model load | {s['model_load_s']} s |",
        f"| Peak VRAM (torch allocated / reserved / nvidia-smi) | {v['torch_allocated']} / {v['torch_reserved']} / {v['nvidia_smi']} GB |",
        f"| Billed container time (estimate) | {c['container_seconds']} s |",
        f"| Estimated compute cost | ${c['high_usd']:.4f} (low ${c['low_usd']:.4f}) |",
        (f"| Client wall time | {r['client_wall_s']} s (of which ~{r['unbilled_overhead_s']} s scheduling, not billed) |"
         if r.get("client_wall_s") is not None else "| Client wall time | n/a (result recovered after the session) |"),
        "",
        f"Cost includes: {c['includes']}. Excludes: {c['excludes']}.",
        f"Rates: {r['rates_source']}",
        ""])
