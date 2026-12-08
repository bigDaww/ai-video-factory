"""Modal implementation of AvatarProvider.

mode="ephemeral": the Modal app lives only while this object is open (`with ModalAvatarProvider(...)`).
                  Nothing stays deployed and nothing can stay warm. Used for benchmarks.
mode="deployed" : calls functions of an app you deployed with `modal deploy -m avatar_gpu.modal_app`.
                  Jobs survive this process restarting, which the production pipeline needs.
Neither mode retries a failed job: a retry is always a new, separately budgeted submission.
"""
from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path

from . import media
from .budget import BudgetLedger
from .provider import (Availability, AvatarClip, AvatarProvider, Capabilities, CostEstimate, GenerationRequest,
                       HostAsset, JobHandle, JobStatus)
from .rates import Rates, cost_usd, load_rates
from .registry import CODE_REVISION, MODELS, ModelSpec, capabilities

SCALEDOWN_S = 2  # scaledown_window set in modal_app.py; added to the high cost estimate


def default_data_dir() -> Path:
    return Path(os.environ.get("AVATAR_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))


class ModalAvatarProvider(AvatarProvider):
    name = "modal"

    def __init__(self, model_key: str, *, data_dir: Path | None = None, gpu: str | None = None,
                 mode: str = "ephemeral", ledger: BudgetLedger | None = None, rates: Rates | None = None,
                 compile_models: bool = False, show_output: bool = True, detach: bool = True,
                 run_timeout_s: int | None = None):
        if model_key not in MODELS:
            raise KeyError(f"Unknown model '{model_key}'. Choose from {sorted(MODELS)}")
        if compile_models:
            raise NotImplementedError("compile/FP8 variants are not wired up yet; the baseline is eager mode.")
        self.spec: ModelSpec = MODELS[model_key]
        self.data_dir = Path(data_dir or default_data_dir())
        self.gpu = gpu or self.spec.default_gpu
        # Hard caps for this provider's calls. run_timeout_s overrides the class default per call (with_options),
        # and the budget ledger reserves exactly (startup + run) x rates.
        self.startup_timeout_s = self.spec.startup_timeout_s
        self.run_timeout_s = int(run_timeout_s or self.spec.run_timeout_s)
        self.mode = mode
        self.ledger = ledger or BudgetLedger(self.data_dir / "budget_ledger.json")
        self.rates = rates or load_rates(self.data_dir)
        self.show_output = show_output
        # detach=True: if this local process dies, Modal keeps the ephemeral app alive until the submitted call
        # finishes, so `python -m avatar_gpu resume` can still collect the result (no duplicate GPU job needed).
        self.detach = detach
        self._stack: contextlib.ExitStack | None = None
        self._results: dict[str, dict] = {}
        for d in ("clips", "jobs", "benchmarks"):
            (self.data_dir / d).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ lifecycle
    def __enter__(self) -> "ModalAvatarProvider":
        import modal
        self._stack = contextlib.ExitStack()
        if self.mode == "ephemeral":
            from . import modal_app
            if self.show_output:
                self._stack.enter_context(modal.enable_output())
            self._stack.enter_context(modal_app.app.run(detach=self.detach))
        return self

    def __exit__(self, *exc) -> None:
        if self._stack:
            self._stack.close()
            self._stack = None

    def _instance(self):
        import modal
        if self.mode == "deployed":
            from .modal_app import APP_NAME
            cls = modal.Cls.from_name(APP_NAME, self.spec.cls_name)
        else:
            if self._stack is None:
                raise RuntimeError("Use `with ModalAvatarProvider(...)` so the Modal app is running")
            from . import modal_app
            cls = getattr(modal_app, self.spec.cls_name)
        opts = {}
        if self.gpu != self.spec.default_gpu:
            opts["gpu"] = self.gpu
        if self.run_timeout_s != self.spec.run_timeout_s:
            opts["timeout"] = self.run_timeout_s
        if opts:
            cls = cls.with_options(**opts)
        return cls()

    # ------------------------------------------------------------------ cost helpers
    def worst_case_usd(self) -> float:
        s = self.spec
        secs = self.startup_timeout_s + self.run_timeout_s
        return cost_usd(self.rates, self.gpu, secs, s.cpu_cores, s.mem_mib)["total_usd"]

    def cost_from_seconds(self, container_seconds: float) -> dict:
        s = self.spec
        low = cost_usd(self.rates, self.gpu, container_seconds, s.cpu_cores, s.mem_mib)
        high = cost_usd(self.rates, self.gpu, container_seconds + SCALEDOWN_S, s.cpu_cores, s.mem_mib)
        return {"low_usd": round(low["total_usd"], 5), "high_usd": round(high["total_usd"], 5),
                "gpu_usd": round(high["gpu_usd"], 5), "cpu_usd": round(high["cpu_usd"], 5),
                "mem_usd": round(high["mem_usd"], 5), "container_seconds": round(container_seconds, 2),
                "includes": "GPU + CPU + memory while the container ran (plus the 2 s scale-down window in high_usd)",
                "excludes": "image build, weight download, volume storage, network egress"}

    # ------------------------------------------------------------------ interface
    def check_availability(self) -> Availability:
        try:
            import modal
        except ImportError:
            return Availability(False, "The 'modal' package is not installed")
        try:
            vol = modal.Volume.from_name(self.spec.weights_volume, create_if_missing=True)
            vol.hydrate()  # real authenticated API call; fails without valid credentials
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            if "token" in msg or "auth" in msg or "credential" in msg or type(e).__name__ == "AuthError":
                return Availability(False, "Modal credentials missing or invalid. Run `modal token new` "
                                           "(or set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET).")
            return Availability(False, f"Could not reach Modal: {type(e).__name__}")
        ready = self.weights_ready(vol)
        if not ready:
            return Availability(False, f"Weights for '{self.spec.key}' are not in volume "
                                       f"'{self.spec.weights_volume}'. Run: python -m avatar_gpu weights download "
                                       f"{self.spec.key} --approve-spend", {"weights_ready": False})
        return Availability(True, "Modal reachable and weights cached", {"weights_ready": True})

    def weights_ready(self, vol=None) -> bool:
        import modal
        vol = vol or modal.Volume.from_name(self.spec.weights_volume, create_if_missing=True)
        marker = {"lite": ".ready_flashhead_lite.json", "pro": ".ready_flashhead_pro.json",
                  "musetalk": ".ready_musetalk.json"}.get(self.spec.weights_key, ".ready_infinitetalk.json")
        try:
            b"".join(vol.read_file(marker))
            return True
        except Exception:  # noqa: BLE001
            return False

    def get_capabilities(self) -> Capabilities:
        return capabilities(self.data_dir, self.spec.key)

    def estimate_cost(self, request: GenerationRequest | None = None) -> CostEstimate:
        expected = None
        for p in sorted((self.data_dir / "benchmarks").glob(f"{self.spec.key}_*.json")):
            try:
                r = json.loads(p.read_text())
                if r.get("status") == "ok" and r.get("gpu") == self.gpu:
                    expected = r["cost"]["high_usd"]
            except Exception:  # noqa: BLE001
                continue
        basis = "last successful benchmark on this GPU" if expected is not None else "no benchmark yet"
        return CostEstimate(expected, round(self.worst_case_usd(), 4), basis, self.gpu)

    def prepare_host(self, image_path: Path) -> HostAsset:
        return media.prepare_host(image_path)

    def _clip_path(self, cache_key: str) -> Path:
        return self.data_dir / "clips" / f"{cache_key}.mp4"

    def submit_generation(self, request: GenerationRequest) -> JobHandle:
        key = request.cache_key(f"{CODE_REVISION}|{self.spec.key}|{self.gpu}")
        now = time.time()
        if self._clip_path(key).exists():  # identical input already generated: no spend
            return JobHandle(f"cache:{key}", "", self.spec.key, key, now)
        worst = self.worst_case_usd()
        ledger_id = self.ledger.reserve(self.spec.budget_group, f"{self.spec.key}@{self.gpu}", worst,
                                        {"cache_key": key, "project": request.project_id, "scene": request.scene_id})
        try:
            inst = self._instance()
            if self.spec.key.startswith("musetalk"):
                if not request.cond_video:
                    raise ValueError("MuseTalk needs a reference video")
                call = inst.generate.spawn(request.cond_video, request.audio_wav_16k,
                                           int(request.options.get("batch_size", 16)))
            elif self.spec.key.startswith("flashhead"):
                call = inst.generate.spawn(request.host.png_bytes, request.audio_wav_16k, request.seed,
                                           bool(request.options.get("use_face_crop", False)))
            else:
                call = inst.generate.spawn(request.host.png_bytes, request.audio_wav_16k, request.prompt,
                                           request.seed, request.audio_seconds, cond_video=request.cond_video,
                                           size=request.options.get("size", "infinitetalk-480"))
        except Exception:
            self.ledger.void(ledger_id, "submission failed before reaching Modal")
            raise
        handle = JobHandle(call.object_id, ledger_id, self.spec.key, key, now)
        from .jobs import JobStore
        JobStore(self.data_dir).save({
            "job_id": handle.job_id, "ledger_id": ledger_id, "model": self.spec.key, "gpu": self.gpu,
            "cache_key": key, "submitted_at": now, "project": request.project_id, "scene": request.scene_id,
            "mode": self.mode, "state": "submitted", "run_timeout_s": self.run_timeout_s,
            "options": request.options})
        return handle

    @staticmethod
    def handle_from_record(rec: dict) -> JobHandle:
        return JobHandle(rec["job_id"], rec["ledger_id"], rec["model"], rec["cache_key"], float(rec["submitted_at"]))

    def _call(self, handle: JobHandle):
        import modal
        return modal.FunctionCall.from_id(handle.job_id)

    def remote_log_lines(self, handle: JobHandle, seen: set, entries: int = 50) -> list[str]:
        """New container log lines for this call (best effort; returns [] if the SDK cannot provide them)."""
        out = []
        for e in self._call(handle).logs.tail(entries=entries):
            msg = str(getattr(e, "message", e)).rstrip()
            k = (str(getattr(e, "timestamp", "")), msg)
            if msg and k not in seen:
                seen.add(k)
                out.append(msg)
        return out

    def scheduling(self, handle: JobHandle) -> dict | None:
        """Where the call is in Modal's queue: input status and the container (task) it was given, if any.
        Uses FunctionCall.get_call_graph(), which Modal documents as best effort; returns None if unavailable."""
        try:
            nodes = self._call(handle).get_call_graph()
        except Exception:  # noqa: BLE001
            return None
        for n in nodes or []:
            if getattr(n, "function_call_id", None) == handle.job_id:
                status = getattr(n, "status", None)
                return {"input_status": getattr(status, "name", str(status)), "task_id": getattr(n, "task_id", "") or ""}
        return None

    def get_status(self, handle: JobHandle, wait_s: float = 0) -> JobStatus:
        """Poll the remote call. wait_s > 0 long-polls on Modal's side (no local busy-waiting)."""
        if handle.job_id.startswith("cache:"):
            return JobStatus("succeeded", "cache hit")
        if handle.job_id in self._results:
            return JobStatus("succeeded")
        import modal
        try:
            self._results[handle.job_id] = self._call(handle).get(timeout=wait_s)
            return JobStatus("succeeded")
        except getattr(modal.exception, "OutputExpiredError", ()):
            return JobStatus("failed", "result expired (Modal keeps results for 7 days)")
        except modal.exception.FunctionTimeoutError:  # subclass of modal's TimeoutError: must be caught first
            return JobStatus("failed", "hit the hard timeout and was stopped")
        except (TimeoutError, modal.exception.TimeoutError):
            return JobStatus("running")
        except Exception as e:  # noqa: BLE001
            return JobStatus("failed", f"{type(e).__name__}: {str(e)[:300]}")

    def download_result(self, handle: JobHandle, dest_dir: Path | None = None) -> AvatarClip:
        dest_dir = Path(dest_dir or self.data_dir / "clips")
        dest_dir.mkdir(parents=True, exist_ok=True)
        clip = self._clip_path(handle.cache_key)
        sidecar = clip.with_suffix(".json")
        if handle.job_id.startswith("cache:"):
            probe = media.probe_video(clip)
            return AvatarClip(clip, probe["width"], probe["height"], probe["fps"] or 25.0, probe["duration_s"],
                              json.loads(sidecar.read_text()) if sidecar.exists() else {}, cache_hit=True)
        import modal
        res = self._results.get(handle.job_id)
        wall_start = handle.submitted_at
        try:
            if res is None:
                wait = self.startup_timeout_s + self.run_timeout_s + 120
                res = self._call(handle).get(timeout=wait)
        except modal.exception.FunctionTimeoutError:
            self.ledger.finish(handle.ledger_id, self.worst_case_usd(), "settled", {"outcome": "timeout"})
            raise
        except Exception as e:  # noqa: BLE001
            elapsed = time.time() - wall_start
            est = self.cost_from_seconds(min(elapsed, self.startup_timeout_s + self.run_timeout_s))
            self.ledger.finish(handle.ledger_id, est["high_usd"], "settled",
                               {"outcome": f"failed: {type(e).__name__}", "note": "estimated from client wall time"})
            raise
        wall_s = time.time() - wall_start
        clip.write_bytes(res["video_bytes"])
        m = res["metrics"]
        probe = media.probe_video(clip)
        cost = self.cost_from_seconds(m["container_total_s"])
        m = {**m, "client_wall_s": round(wall_s, 2),
             "unbilled_overhead_s": round(max(0.0, wall_s - m["container_total_s"]), 2),
             "output": probe, "cost": cost}
        sidecar.write_text(json.dumps(m, indent=2))
        self.ledger.finish(handle.ledger_id, cost["high_usd"], "finished", {"container_s": m["container_total_s"]})
        out = dest_dir / clip.name
        if out != clip:
            out.write_bytes(clip.read_bytes())
        return AvatarClip(out, probe["width"], probe["height"], probe["fps"] or 25.0, probe["duration_s"], m)

    def cancel_job(self, handle: JobHandle) -> None:
        if handle.job_id.startswith("cache:"):
            return
        sched = self.scheduling(handle)  # read BEFORE cancelling, while the queue state is still meaningful
        self._call(handle).cancel(terminate_containers=True)
        if sched is not None and sched["input_status"] == "PENDING" and not sched["task_id"]:
            # Modal never assigned a container, so no GPU, CPU or memory time was billed for this call.
            self.ledger.finish(handle.ledger_id, 0.0, "settled",
                               {"outcome": "cancelled", "note": "never scheduled: input PENDING with no task "
                                                                "(no container started); check the Modal usage page"})
            return
        elapsed = time.time() - handle.submitted_at
        est = self.cost_from_seconds(min(elapsed, self.startup_timeout_s + self.run_timeout_s))
        self.ledger.finish(handle.ledger_id, est["high_usd"], "settled",
                           {"outcome": "cancelled", "note": "upper bound from client wall time",
                            "scheduling": sched})
