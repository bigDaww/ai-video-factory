"""MuseTalk 1.5 benchmark wiring and the InfiniteTalk pause. Modal is faked (no GPU, no network)."""
import subprocess

import pytest

from avatar_gpu import bench, media
from avatar_gpu.budget import BudgetLedger
from avatar_gpu.jobs import JobStore
from avatar_gpu.media import find_ffmpeg
from avatar_gpu.modal_provider import ModalAvatarProvider


def _video(path, w, h, seconds, fps=30):
    r = subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        f"testsrc=size={w}x{h}:rate={fps}:duration={seconds}", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return path


def test_reference_keeps_source_resolution_and_downscales_only_above_1080p(tmp_path):
    _, _, info = media.prepare_reference_video(_video(tmp_path / "a.mp4", 1280, 720, 11), 10.0, None, None,
                                               max_side=1920)
    assert (info["prepared"]["width"], info["prepared"]["height"], info["prepared"]["fps"]) == (1280, 720, 25.0)
    _, _, big = media.prepare_reference_video(_video(tmp_path / "b.mp4", 2560, 1440, 11), 10.0, None, None,
                                              max_side=1920)
    assert (big["prepared"]["width"], big["prepared"]["height"]) == (1920, 1080)


def test_plan_fits_the_050_budget_with_weights(tmp_path):
    p = bench.plan("musetalk-v15", tmp_path)
    assert p["gpu"] == "L4" and p["budget_group"] == "musetalk" and p["group_cap_usd"] == 0.5
    assert p["hard_timeouts_s"] == {"startup": 300, "run": 900}
    weights_worst = 1800 * (2 * 0.0000131 + 4 * 0.00000222)
    assert p["worst_case_usd"] + weights_worst < 0.5 and p["output_size"].startswith("same as the reference")
    with pytest.raises(ValueError):
        bench.plan("musetalk-v15", tmp_path, resolution="720")


def test_submission_sends_full_resolution_video_and_reserves_budget(tmp_path, voice_mp3, monkeypatch):
    sent = {}

    class Call:
        object_id = "fc-mt"

    class Method:
        def spawn(self, *a, **k):
            sent["args"] = a
            return Call()

    class Inst:
        generate = Method()

    ref = _video(tmp_path / "host.mp4", 1920, 1080, 11)
    p = ModalAvatarProvider("musetalk-v15", data_dir=tmp_path)
    monkeypatch.setattr(p, "_instance", lambda: Inst())
    req = bench.build_request("musetalk-v15", None, voice_mp3, 10.0, 42, None, False, video=ref)
    assert (req.host.width, req.host.height) == (1920, 1080)
    h = p.submit_generation(req)
    assert sent["args"][0] == req.cond_video and sent["args"][2] == 16
    e = BudgetLedger(tmp_path / "budget_ledger.json").entry(h.ledger_id)
    assert e["group"] == "musetalk" and e["reserved_usd"] == pytest.approx(p.worst_case_usd(), abs=1e-6)
    assert JobStore(tmp_path).load(h.job_id)["model"] == "musetalk-v15"


def test_musetalk_requires_a_video(tmp_path, host_png, voice_mp3, monkeypatch):
    p = ModalAvatarProvider("musetalk-v15", data_dir=tmp_path)
    monkeypatch.setattr(p, "_instance", lambda: object())
    req = bench.build_request("musetalk-v15", host_png, voice_mp3, 10.0, 42, None, False)
    with pytest.raises(ValueError):
        p.submit_generation(req)
    assert BudgetLedger(tmp_path / "budget_ledger.json").spent("musetalk") == 0


def test_infinitetalk_paid_runs_are_paused(tmp_path, voice_mp3, monkeypatch):
    monkeypatch.setattr(ModalAvatarProvider, "check_availability", lambda self: (_ for _ in ()).throw(AssertionError))
    ref = _video(tmp_path / "host.mp4", 1280, 720, 11)
    with pytest.raises(RuntimeError, match="paused"):
        bench.run_benchmark("infinitetalk-fast", None, voice_mp3, video=ref, resolution="480", data_dir=tmp_path,
                            approve_spend=True)
    assert bench.run_benchmark("infinitetalk-fast", None, voice_mp3, video=ref, resolution="480",
                               data_dir=tmp_path)["status"] == "dry_run"  # dry runs still work
