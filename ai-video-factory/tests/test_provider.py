"""ModalAvatarProvider behaviour with Modal faked out."""
import json

import pytest

from avatar_gpu import bench, media
from avatar_gpu.budget import BudgetExceeded, BudgetLedger
from avatar_gpu.modal_provider import ModalAvatarProvider
from avatar_gpu.provider import AvatarProvider


class FakeCall:
    def __init__(self, result=None, exc=None, pending=False):
        self.object_id = "fc-123"
        self._result, self._exc, self._pending, self.cancelled = result, exc, pending, False

    def get(self, timeout=None):
        if self._pending and timeout == 0:
            raise TimeoutError()
        if self._exc:
            raise self._exc
        return self._result

    def cancel(self, terminate_containers=False):
        self.cancelled = True


class FakeMethod:
    def __init__(self, call, log):
        self.call, self.log = call, log

    def spawn(self, *a, **k):
        self.log.append(a)
        return self.call


class FakeInstance:
    def __init__(self, call, log):
        self.generate = FakeMethod(call, log)


@pytest.fixture
def prov(tmp_path, monkeypatch):
    p = ModalAvatarProvider("flashhead-lite", data_dir=tmp_path, ledger=BudgetLedger(tmp_path / "l.json", {"lite": 0.5}))
    p.spawned = []
    p.call = FakeCall()
    monkeypatch.setattr(p, "_instance", lambda: FakeInstance(p.call, p.spawned))
    monkeypatch.setattr(p, "_call", lambda h: p.call)
    return p


def request(prov, host_png, voice_mp3):
    host = prov.prepare_host(host_png)
    wav, sha, dur = media.prepare_audio(voice_mp3, 10)
    from avatar_gpu.provider import GenerationRequest
    return GenerationRequest("flashhead-lite", host, wav, sha, dur)


def result_for(sample_mp4):
    return {"video_bytes": sample_mp4.read_bytes(),
            "metrics": {"container_total_s": 60.0, "container_boot_to_ready_s": 30.0, "model_load_s": 20.0,
                        "inference_s": 12.0, "peak_allocated_gb": 9.1, "peak_reserved_gb": 10.2,
                        "peak_nvidia_smi_gb": 11.0}}


def test_is_a_provider(prov):
    assert isinstance(prov, AvatarProvider)
    for m in ("check_availability", "get_capabilities", "estimate_cost", "prepare_host", "submit_generation",
              "get_status", "download_result", "cancel_job"):
        assert callable(getattr(prov, m))


def test_happy_path_records_cost_and_writes_clip(prov, host_png, voice_mp3, sample_mp4):
    req = request(prov, host_png, voice_mp3)
    prov.call = FakeCall(result=result_for(sample_mp4))
    h = prov.submit_generation(req)
    assert len(prov.spawned) == 1 and prov.ledger.spent("lite") == pytest.approx(prov.worst_case_usd(), abs=1e-5)
    assert prov.get_status(h).state == "succeeded"
    clip = prov.download_result(h)
    assert clip.path.exists() and (clip.width, clip.height) == (512, 512)
    cost = clip.metrics["cost"]
    assert cost["container_seconds"] == 60.0 and 0.013 < cost["high_usd"] < 0.02  # ~60 s of L4 + CPU + memory
    assert prov.ledger.spent("lite") == pytest.approx(cost["high_usd"], abs=1e-5)  # reservation replaced by the estimate
    # identical request again: served from cache, no second Modal call, no spend
    h2 = prov.submit_generation(req)
    assert h2.job_id.startswith("cache:") and len(prov.spawned) == 1
    assert prov.download_result(h2).cache_hit


def test_over_budget_is_refused_before_anything_is_sent(prov, host_png, voice_mp3):
    prov.ledger.caps["lite"] = 0.05
    with pytest.raises(BudgetExceeded):
        prov.submit_generation(request(prov, host_png, voice_mp3))
    assert prov.spawned == []


def test_failed_submission_releases_the_reservation(prov, host_png, voice_mp3, monkeypatch):
    def boom():
        raise RuntimeError("no network")
    monkeypatch.setattr(prov, "_instance", boom)
    with pytest.raises(RuntimeError):
        prov.submit_generation(request(prov, host_png, voice_mp3))
    assert prov.ledger.spent("lite") == 0


def test_status_pending_then_failed_job_is_settled_without_retry(prov, host_png, voice_mp3):
    req = request(prov, host_png, voice_mp3)
    prov.call = FakeCall(pending=True)
    h = prov.submit_generation(req)
    assert prov.get_status(h).state == "running"
    prov.call = FakeCall(exc=ValueError("CUDA out of memory"))
    assert prov.get_status(h).state == "failed"
    with pytest.raises(ValueError):
        prov.download_result(h)
    assert prov.spawned.__len__() == 1  # no automatic retry
    entry = prov.ledger.summary()["entries"][0]
    assert entry["status"] == "settled" and entry["actual_usd"] is not None


def test_cancel_settles_ledger(prov, host_png, voice_mp3):
    h = prov.submit_generation(request(prov, host_png, voice_mp3))
    prov.cancel_job(h)
    assert prov.call.cancelled and prov.ledger.summary()["entries"][0]["status"] == "settled"


def test_estimate_uses_benchmark_once_available(prov):
    assert prov.estimate_cost().expected_usd is None
    (prov.data_dir / "benchmarks" / "flashhead-lite_x.json").write_text(
        json.dumps({"status": "ok", "gpu": "L4", "cost": {"high_usd": 0.0123}}))
    assert prov.estimate_cost().expected_usd == 0.0123


def test_benchmark_without_approval_is_a_dry_run(tmp_path, host_png, voice_mp3, monkeypatch):
    def forbidden(self):
        raise AssertionError("Modal must not be touched without --approve-spend")
    monkeypatch.setattr(ModalAvatarProvider, "__enter__", forbidden)
    monkeypatch.setattr(ModalAvatarProvider, "check_availability", forbidden)
    out = bench.run_benchmark("flashhead-lite", host_png, voice_mp3, data_dir=tmp_path)
    assert out["status"] == "dry_run" and out["plan"]["persistent_warm_gpu"] is False


def test_benchmark_refuses_when_plan_exceeds_budget(tmp_path, host_png, voice_mp3):
    led = BudgetLedger(tmp_path / "budget_ledger.json", {"lite": 0.01, "pro_infinitetalk": 3.0})
    with pytest.raises(BudgetExceeded):
        bench.run_benchmark("flashhead-lite", host_png, voice_mp3, data_dir=tmp_path, approve_spend=True)
