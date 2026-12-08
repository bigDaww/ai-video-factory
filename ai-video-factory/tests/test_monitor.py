"""In-process monitoring, job records and reconnect. Modal is faked: this proves our logic, not the real API."""
import json

import pytest

from avatar_gpu import bench, media
from avatar_gpu.budget import BudgetLedger
from avatar_gpu.jobs import JobStore
from avatar_gpu.modal_provider import ModalAvatarProvider
from avatar_gpu.provider import GenerationRequest


class Entry:
    def __init__(self, ts, message):
        self.timestamp, self.message = ts, message


class Logs:
    def __init__(self, lines=(), broken=False):
        self.lines, self.broken = list(lines), broken

    def tail(self, entries=100):
        if self.broken:
            raise RuntimeError("no logs API")
        return [Entry(i, m) for i, m in enumerate(self.lines)]


class Call:
    """Pending for `pending_polls` calls to get(), then returns `result` or raises `exc`."""
    def __init__(self, result=None, exc=None, pending_polls=0, logs=None):
        self.object_id = "fc-abc"
        self.result, self.exc, self.pending, self.polls = result, exc, pending_polls, []
        self.logs = logs or Logs()
        self.cancelled = False

    def get(self, timeout=None):
        self.polls.append(timeout)
        if self.pending > 0:
            self.pending -= 1
            raise TimeoutError()
        if self.exc:
            raise self.exc
        return self.result

    def cancel(self, terminate_containers=False):
        self.cancelled = True


def _result(sample_mp4):
    return {"video_bytes": sample_mp4.read_bytes(),
            "metrics": {"container_total_s": 80.0, "container_boot_to_ready_s": 40.0, "model_load_s": 25.0,
                        "inference_s": 20.0, "peak_allocated_gb": 9.0, "peak_reserved_gb": 10.0,
                        "peak_nvidia_smi_gb": 11.0, "effective_gen_fps": 12.5, "realtime_factor": 0.5}}


@pytest.fixture
def fake_modal(monkeypatch):
    state = {"call": Call(), "spawned": 0}

    class Method:
        def spawn(self, *a, **k):
            state["spawned"] += 1
            return state["call"]

    class Inst:
        generate = Method()

    monkeypatch.setattr(ModalAvatarProvider, "_instance", lambda self: Inst())
    monkeypatch.setattr(ModalAvatarProvider, "_call", lambda self, h: state["call"])
    monkeypatch.setattr(ModalAvatarProvider, "__enter__", lambda self: self)
    monkeypatch.setattr(ModalAvatarProvider, "__exit__", lambda self, *a: None)
    monkeypatch.setattr(ModalAvatarProvider, "check_availability",
                        lambda self: __import__("avatar_gpu.provider", fromlist=["Availability"]).Availability(True, "ok"))
    monkeypatch.setattr(bench, "POLL_S", 0.01)
    return state


def _submit_pending(tmp_path, host_png, voice_mp3, fake_modal):
    p = ModalAvatarProvider("flashhead-lite", data_dir=tmp_path)
    wav, sha, dur = media.prepare_audio(voice_mp3, 10)
    h = p.submit_generation(GenerationRequest("flashhead-lite", p.prepare_host(host_png), wav, sha, dur))
    return p, h


def test_submission_is_recorded_for_reconnect(tmp_path, host_png, voice_mp3, fake_modal):
    p, h = _submit_pending(tmp_path, host_png, voice_mp3, fake_modal)
    rec = JobStore(tmp_path).load(h.job_id)
    assert rec["state"] == "submitted" and rec["ledger_id"] == h.ledger_id
    assert [r["job_id"] for r in JobStore(tmp_path).active(p.ledger)] == [h.job_id]


def test_bench_reconnects_to_unfinished_job_instead_of_submitting(tmp_path, host_png, voice_mp3, sample_mp4, fake_modal):
    _submit_pending(tmp_path, host_png, voice_mp3, fake_modal)
    assert fake_modal["spawned"] == 1
    fake_modal["call"].result, fake_modal["call"].pending = _result(sample_mp4), 2
    out = bench.run_benchmark("flashhead-lite", host_png, voice_mp3, data_dir=tmp_path, approve_spend=True)
    assert fake_modal["spawned"] == 1  # no duplicate GPU job
    assert out["status"] == "ok" and out["effective_gen_fps"] == 12.5
    assert all(t and t > 0 for t in fake_modal["call"].polls)  # long-polls, never a busy get(timeout=0)
    assert JobStore(tmp_path).active(BudgetLedger(tmp_path / "budget_ledger.json")) == []
    assert "status=running" in (tmp_path / "logs" / "monitor.log").read_text()


def test_resume_collects_result_and_settles_ledger(tmp_path, host_png, voice_mp3, sample_mp4, fake_modal):
    p, h = _submit_pending(tmp_path, host_png, voice_mp3, fake_modal)
    fake_modal["call"] = Call(result=_result(sample_mp4), pending_polls=1, logs=Logs(["model loaded", "chunk 1"]))
    out = bench.resume_job(data_dir=tmp_path)
    assert out["status"] == "ok" and fake_modal["spawned"] == 1
    entry = BudgetLedger(tmp_path / "budget_ledger.json").entry(h.ledger_id)
    assert entry["status"] == "finished" and entry["actual_usd"] < entry["reserved_usd"]
    assert JobStore(tmp_path).load(h.job_id)["state"] == "succeeded"
    assert json.loads(next((tmp_path / "benchmarks").glob("flashhead-lite_*.json")).read_text())["status"] == "ok"
    log = (tmp_path / "logs" / "monitor.log").read_text()
    assert "[remote] model loaded" in log and "Report written" in log
    assert bench.resume_job(data_dir=tmp_path)["status"] == "nothing_to_resume"  # second resume spends nothing


def test_hard_timeout_is_reported_as_failed_not_running(tmp_path, host_png, voice_mp3, fake_modal):
    import modal
    p, h = _submit_pending(tmp_path, host_png, voice_mp3, fake_modal)
    fake_modal["call"] = Call(exc=modal.exception.FunctionTimeoutError("timeout"))
    assert p.get_status(h, wait_s=1).state == "failed"


def test_broken_remote_logs_do_not_stop_monitoring(tmp_path, host_png, voice_mp3, sample_mp4, fake_modal):
    _submit_pending(tmp_path, host_png, voice_mp3, fake_modal)
    fake_modal["call"] = Call(result=_result(sample_mp4), pending_polls=1, logs=Logs(broken=True))
    assert bench.resume_job(data_dir=tmp_path)["status"] == "ok"


def test_container_result_is_plain_python():
    """Regression: the first real run returned torch.__version__ (a TorchVersion object), so the local client,
    which has no torch, could not unpickle the result. _finish must return built-in types only."""
    import pickle
    from avatar_gpu import modal_app

    class TorchVersionLike(str):  # stand-in for a type that only exists where torch is installed
        pass

    res = modal_app._finish({"video_bytes": bytearray(b"mp4"), "metrics": {"env": {"torch": TorchVersionLike("2.7.1")},
                                                                         "chunks": (1, 2)}}, 0.0, 0.0)
    assert type(res["metrics"]["env"]["torch"]) is str and type(res["video_bytes"]) is bytes
    assert b"TorchVersionLike" not in pickle.dumps(res)


class Node:
    def __init__(self, status, task_id=""):
        self.function_call_id, self.task_id = "fc-abc", task_id
        self.status = type("S", (), {"name": status})()


def test_cancel_of_never_scheduled_job_costs_nothing(tmp_path, host_png, voice_mp3, fake_modal):
    p, h = _submit_pending(tmp_path, host_png, voice_mp3, fake_modal)
    fake_modal["call"].get_call_graph = lambda: [Node("PENDING")]
    p.cancel_job(h)
    e = BudgetLedger(tmp_path / "budget_ledger.json").entry(h.ledger_id)
    assert e["status"] == "settled" and e["actual_usd"] == 0.0 and "never scheduled" in e["meta"]["note"]


def test_cancel_of_started_job_keeps_conservative_charge(tmp_path, host_png, voice_mp3, fake_modal):
    p, h = _submit_pending(tmp_path, host_png, voice_mp3, fake_modal)
    fake_modal["call"].get_call_graph = lambda: [Node("PENDING", task_id="ta-1")]
    p.cancel_job(h)
    assert BudgetLedger(tmp_path / "budget_ledger.json").entry(h.ledger_id)["actual_usd"] > 0


def test_orphan_gpu_reservation_blocks_new_submission(tmp_path, host_png, voice_mp3, fake_modal):
    BudgetLedger(tmp_path / "budget_ledger.json").reserve("lite", "flashhead-lite@L4", 0.19)
    with pytest.raises(RuntimeError, match="no job record"):
        bench.run_benchmark("flashhead-lite", host_png, voice_mp3, data_dir=tmp_path, approve_spend=True)
    assert fake_modal["spawned"] == 0
