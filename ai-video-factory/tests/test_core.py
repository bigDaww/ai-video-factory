import json
from pathlib import Path

import pytest

from avatar_gpu import media
from avatar_gpu.budget import BudgetExceeded, BudgetLedger
from avatar_gpu.rates import cost_usd, load_rates
from avatar_gpu.registry import CAPABILITIES, MODELS, capabilities
from avatar_gpu.runners.infinitetalk import PROFILES, frame_plan


# ---------------------------------------------------------------- budget
def test_budget_refuses_before_spending(tmp_path):
    led = BudgetLedger(tmp_path / "l.json", {"g": 3.0})
    a = led.reserve("g", "a", 1.5)
    led.reserve("g", "b", 1.4)
    with pytest.raises(BudgetExceeded):
        led.reserve("g", "c", 0.2)
    led.finish(a, 0.30)  # measured cost replaces the worst-case reservation
    assert led.remaining("g") == pytest.approx(3.0 - 0.30 - 1.4)
    led.reserve("g", "c", 0.2)  # fits now that the first job cost less than its worst case


def test_budget_actual_never_exceeds_reservation_and_survives_restart(tmp_path):
    p = tmp_path / "l.json"
    led = BudgetLedger(p, {"g": 1.0})
    i = led.reserve("g", "x", 0.4)
    led.finish(i, 9.99)  # a bad estimate cannot push the ledger past what was reserved
    assert BudgetLedger(p, {"g": 1.0}).spent("g") == pytest.approx(0.4)


def test_void_only_when_nothing_was_sent(tmp_path):
    led = BudgetLedger(tmp_path / "l.json", {"g": 1.0})
    i = led.reserve("g", "x", 0.9)
    led.void(i, "failed locally")
    assert led.remaining("g") == pytest.approx(1.0)


def test_unknown_group(tmp_path):
    with pytest.raises(KeyError):
        BudgetLedger(tmp_path / "l.json", {"g": 1.0}).reserve("nope", "x", 0.1)


# ---------------------------------------------------------------- rates
def test_cost_formula_and_override(tmp_path):
    r = load_rates()
    c = cost_usd(r, "L4", 100, cpu_cores=2, mem_mib=12288)
    assert c["gpu_usd"] == pytest.approx(0.0222)
    assert c["total_usd"] == pytest.approx(100 * (0.000222 + 2 * 0.0000131 + 12 * 0.00000222))
    (tmp_path / "rates.json").write_text(json.dumps({"gpu": {"L4": 0.001}, "source": "mine"}))
    r2 = load_rates(tmp_path)
    assert r2.gpu["L4"] == 0.001 and r2.source == "mine"
    with pytest.raises(KeyError):
        cost_usd(r, "Z9000", 1, 1, 1024)


def test_every_model_fits_inside_its_cap_alone():
    from avatar_gpu.budget import DEFAULT_GROUPS
    r = load_rates()
    for m in MODELS.values():
        worst = cost_usd(r, m.default_gpu, m.startup_timeout_s + m.run_timeout_s, m.cpu_cores, m.mem_mib)["total_usd"]
        if m.key == "infinitetalk-standard":
            # Deliberate: 40-step InfiniteTalk at a realistic timeout costs more than the $3 cap, so the ledger
            # refuses it until the cap is raised on purpose (see test_v2v).
            assert worst > DEFAULT_GROUPS[m.budget_group], (m.key, worst)
            continue
        assert worst < DEFAULT_GROUPS[m.budget_group], (m.key, worst)


def test_approved_budget_covers_pro_plus_infinitetalk_fast():
    r = load_rates()
    tot = sum(cost_usd(r, MODELS[k].default_gpu, MODELS[k].startup_timeout_s + MODELS[k].run_timeout_s,
                       MODELS[k].cpu_cores, MODELS[k].mem_mib)["total_usd"]
              for k in ("flashhead-pro", "infinitetalk-fast"))
    assert tot < 3.0


# ---------------------------------------------------------------- media
def test_prepare_host_warns_and_normalises(tmp_path):
    from PIL import Image
    p = tmp_path / "wide.jpg"
    Image.new("RGB", (600, 300), (1, 2, 3)).save(p)
    h = media.prepare_host(p)
    assert h.png_bytes[:4] == b"\x89PNG" and len(h.warnings) == 2


def test_prepare_host_rejects_non_image(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("no")
    with pytest.raises(media.MediaError):
        media.prepare_host(p)


def test_prepare_audio_trims_mp3_to_16k_mono(voice_mp3):
    wav, sha, dur = media.prepare_audio(voice_mp3, 10.0)
    assert dur == pytest.approx(10.0, abs=0.05) and len(sha) == 64
    import io, wave
    with wave.open(io.BytesIO(wav)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)


def test_short_audio_needs_explicit_opt_in(voice_wav_short):
    with pytest.raises(media.MediaError):
        media.prepare_audio(voice_wav_short, 10.0)
    _, _, dur = media.prepare_audio(voice_wav_short, 10.0, allow_short=True)
    assert dur == pytest.approx(4.0, abs=0.05)


def test_probe_video(sample_mp4):
    v = media.probe_video(sample_mp4)
    assert (v["width"], v["height"]) == (512, 512) and v["has_audio"] and v["fps"] == 25.0


# ---------------------------------------------------------------- model facts
def test_frame_plan_follows_4n_plus_1_rule():
    chunk, total, mode = frame_plan(10.0)
    assert (chunk, mode) == (81, "streaming") and (total - 1) % 4 == 0 and total <= 250 - 5
    chunk, total, mode = frame_plan(2.0)
    assert mode == "clip" and chunk == total and (total - 1) % 4 == 0


def test_infinitetalk_profiles_match_documented_defaults():
    s = PROFILES["standard"]
    assert (s["steps"], s["text_cfg"], s["audio_cfg"], s["motion_frame"]) == (40, 5.0, 4.0, 9)  # README/argparse
    f = PROFILES["fusionx_fast"]
    assert f["steps"] == 8 and f["lora"] and f["teacache"]


def test_nothing_is_marked_verified_without_a_benchmark(tmp_path):
    for k in MODELS:
        assert capabilities(tmp_path, k).verified is False
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "flashhead-lite_abc.json").write_text(json.dumps({"status": "ok"}))
    assert capabilities(tmp_path, "flashhead-lite").verified is True
    assert capabilities(tmp_path, "flashhead-pro").verified is False


def test_unknown_capabilities_are_not_guessed():
    assert CAPABILITIES["flashhead-lite"].hand_gestures is False  # documented: portrait-only
    assert CAPABILITIES["infinitetalk-fast"].hand_gestures is None  # not claimed by authors
    assert CAPABILITIES["flashhead-lite"].required_vram_gb is None  # measured, not assumed


# ---------------------------------------------------------------- modal app definition
def test_modal_app_cost_controls_are_in_place():
    from avatar_gpu import modal_app
    for key in MODELS:
        kw = modal_app._kw(key, None, None)
        assert kw["retries"] == 0 and kw["max_containers"] == 1 and kw["single_use_containers"] is True
        assert kw["scaledown_window"] == 2
        assert kw["timeout"] == MODELS[key].run_timeout_s and kw["startup_timeout"] == MODELS[key].startup_timeout_s
        assert "min_containers" not in kw and "buffer_containers" not in kw
    src = Path(modal_app.__file__).read_text()
    assert "min_containers=" not in src and "buffer_containers=" not in src
