"""InfiniteTalk video-to-video preparation, host-library selection and budgeting. Modal is faked (no GPU, no network)."""
import json
import subprocess

import pytest

from avatar_gpu import bench, media
from avatar_gpu.budget import BudgetExceeded, BudgetLedger
from avatar_gpu.host_library import record_use, select_reference
from avatar_gpu.jobs import JobStore
from avatar_gpu.media import MediaError, find_ffmpeg
from avatar_gpu.modal_provider import ModalAvatarProvider


def _video(path, w, h, seconds, fps=30):
    r = subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        f"testsrc=size={w}x{h}:rate={fps}:duration={seconds}", "-f", "lavfi", "-i",
                        f"sine=duration={seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-shortest", str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return path


@pytest.fixture
def ref16x9(tmp_path):
    return _video(tmp_path / "host_a.mp4", 1280, 720, 11)


def test_reference_is_normalised_to_model_size_and_25fps(ref16x9):
    data, sha, info = media.prepare_reference_video(ref16x9, 10.0, 1280, 704)
    p = info["prepared"]
    assert (p["width"], p["height"], p["fps"]) == (1280, 704, 25.0)
    assert 10.0 <= p["duration_s"] <= 10.6 and len(sha) == 64 and data
    assert info["source"]["fps"] == 30.0
    data2, _, info2 = media.prepare_reference_video(ref16x9, 10.0, 896, 448, anchor="top")
    assert (info2["prepared"]["width"], info2["prepared"]["height"]) == (896, 448)


def test_reference_must_be_16x9_and_long_enough(tmp_path):
    with pytest.raises(MediaError, match="16:9"):
        media.check_reference_video(_video(tmp_path / "square.mp4", 640, 640, 11), 10.0)
    with pytest.raises(MediaError, match="at least"):
        media.check_reference_video(_video(tmp_path / "short.mp4", 1280, 720, 6), 10.0)


def test_host_library_picks_least_used_eligible_clip(tmp_path):
    lib = tmp_path / "channel_a"
    lib.mkdir()
    _video(lib / "b_take.mp4", 1280, 720, 11)
    _video(lib / "a_take.mp4", 1920, 1080, 12)
    _video(lib / "too_short.mp4", 1280, 720, 5)
    _video(lib / "vertical.mp4", 720, 1280, 12)
    first = select_reference(lib, 10.0)
    assert first.name == "a_take.mp4"
    record_use(lib, first)
    assert select_reference(lib, 10.0).name == "b_take.mp4"  # rotates to the unused clip
    with pytest.raises(MediaError, match="No usable reference"):
        select_reference(lib, 30.0)


def test_worst_case_depends_on_resolution_and_standard_exceeds_budget(tmp_path):
    fast480 = bench.plan("infinitetalk-fast", tmp_path, resolution="480")
    fast720 = bench.plan("infinitetalk-fast", tmp_path, resolution="720")
    std480 = bench.plan("infinitetalk-standard", tmp_path, resolution="480")
    assert fast480["hard_timeouts_s"] == {"startup": 300, "run": 1800}
    assert fast480["output_size"].startswith("896x448") and fast720["output_size"].startswith("1280x704")
    assert fast480["worst_case_usd"] == pytest.approx(2100 * (0.000542 + 4 * 0.0000131 + 48 * 0.00000222), abs=1e-3)
    assert fast480["within_budget"] and fast720["worst_case_usd"] > fast480["worst_case_usd"]
    assert std480["within_budget"] is False  # refused by the ledger at the current $3 cap
    assert fast480["weights_gb"] == 93.3
    with pytest.raises(ValueError):
        bench.plan("flashhead-lite", tmp_path, resolution="720")


def test_v2v_submission_sends_video_size_and_records_timeout(tmp_path, ref16x9, voice_mp3, monkeypatch):
    sent = {}

    class Call:
        object_id = "fc-v2v"

    class Method:
        def spawn(self, *a, **k):
            sent["args"], sent["kwargs"] = a, k
            return Call()

    class Inst:
        generate = Method()

    p = ModalAvatarProvider("infinitetalk-fast", data_dir=tmp_path, run_timeout_s=3300)
    monkeypatch.setattr(p, "_instance", lambda: Inst())
    req = bench.build_request("infinitetalk-fast", None, voice_mp3, 10.0, 42, None, False, video=ref16x9,
                              resolution="720")
    h = p.submit_generation(req)
    assert sent["kwargs"]["size"] == "infinitetalk-720" and sent["kwargs"]["cond_video"] == req.cond_video
    assert sent["args"][0] == b""  # no image is uploaded alongside the video
    rec = JobStore(tmp_path).load(h.job_id)
    assert rec["run_timeout_s"] == 3300 and rec["options"]["resolution"] == "720"
    reserved = BudgetLedger(tmp_path / "budget_ledger.json").entry(h.ledger_id)["reserved_usd"]
    assert reserved == pytest.approx(p.worst_case_usd(), abs=1e-6) and p.startup_timeout_s + p.run_timeout_s == 3600
    req480 = bench.build_request("infinitetalk-fast", None, voice_mp3, 10.0, 42, None, False, video=ref16x9,
                                 resolution="480")
    assert req480.cache_key("x") != req.cache_key("x")


def test_standard_dry_run_is_refused_before_any_modal_call(tmp_path, ref16x9, voice_mp3, monkeypatch):
    def forbidden(self):
        raise AssertionError("Modal must not be touched")
    monkeypatch.setattr(ModalAvatarProvider, "__enter__", forbidden)
    monkeypatch.setattr(ModalAvatarProvider, "check_availability", forbidden)
    with pytest.raises(BudgetExceeded):
        bench.run_benchmark("infinitetalk-standard", None, voice_mp3, video=ref16x9, resolution="480",
                            data_dir=tmp_path)
    out = bench.run_benchmark("infinitetalk-fast", None, voice_mp3, video=ref16x9, resolution="720", data_dir=tmp_path)
    assert out["status"] == "dry_run" and out["plan"]["resolution"] == "720"
