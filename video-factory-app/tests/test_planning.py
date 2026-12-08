"""Pure logic: scene planning, timing snap, captions. No FFmpeg, no network."""
import random

import pytest

from factory.captions import build_cues, to_srt
from factory.director import plan
from factory.profiles import CaptionStyle, new_profile
from factory.timing import align_chunk


def _timeline(total_target=600.0, seed=1):
    rng = random.Random(seed)
    sentences, words, sections, t = [], [], [], 0.0
    sec = -1
    while t < total_target:
        if sec < 0 or rng.random() < 0.08:
            sec += 1
            sections.append({"id": f"s{sec + 1:02d}", "title": f"Chapter {sec + 1}"})
        n = rng.randint(4, 24)  # words per sentence; about 0.38 s per word (~150 wpm with pauses)
        first = len(words)
        for k in range(n):
            words.append({"i": len(words), "w": "word" + ("." if k == n - 1 else ""), "start": t + k * 0.38,
                          "end": t + k * 0.38 + 0.33, "sec": sec})
        dur = words[-1]["end"] - t
        sentences.append({"id": f"t{len(sentences) + 1:04d}", "text": "Some words here.", "start": t, "end": t + dur,
                          "section": sec, "first_word": first, "last_word": len(words) - 1})
        t += dur + rng.uniform(0.15, 0.5)
    return sentences, words, sections, t


def test_plan_hits_ratio_without_gaps_and_respects_lengths():
    prof = new_profile("t", "T", llm="mock", tts="mock", image="mock")
    for seed in range(5):
        sentences, words, sections, total = _timeline(seed=seed)
        res = plan(sentences, words, sections, total, prof, "topic")
        sc, st = res["scenes"], res["stats"]
        assert sc[0]["type"] == "talking_head"  # the hook is on the host
        assert sc[0]["start_frame"] == 0 and sc[-1]["end_frame"] == st["frames"]
        assert all(a["end_frame"] == b["start_frame"] for a, b in zip(sc, sc[1:]))
        assert 0.27 <= st["talking_head_ratio"] <= 0.33, st["talking_head_ratio"]
        assert len(st["length_exceptions"]) <= max(1, len(sc) // 20), st["length_exceptions"]
        kinds = st["by_type"]
        assert kinds["broll_image"] > kinds["broll_ai_video"] > 0 and kinds["graphic"] >= 0


def test_plan_ratio_is_configurable():
    for ratio in (0.0, 0.15, 0.5):
        prof = new_profile("t", "T", llm="mock", tts="mock", image="mock", talking_head_ratio=ratio)
        sentences, words, sections, total = _timeline(seed=7)
        st = plan(sentences, words, sections, total, prof, "topic")["stats"]
        assert abs(st["talking_head_ratio"] - ratio) <= 0.03 + 1e-9, (ratio, st["talking_head_ratio"])


def test_long_episode_respects_five_avatar_clip_cap():
    profile = new_profile("t", "T", llm="mock", tts="mock", image="none")
    profile.mix.talking_head_max_clips = 5
    sentences, words, sections, total = _timeline(total_target=900)
    result = plan(sentences, words, sections, total, profile, "topic")
    avatars = [scene for scene in result["scenes"] if scene["type"] == "talking_head"]
    assert len(avatars) == 5
    assert avatars[0]["start_frame"] == 0
    assert all(scene["duration"] <= 20.05 for scene in avatars)
    assert result["stats"]["ratio_ok"]


def test_sentence_boundaries_snap_to_detected_pauses():
    words = "One two three. Four five six. Seven eight nine.".split()
    times, snapped = align_chunk(words, 0.0, 6.0, [(1.9, 2.2), (3.9, 4.2)])
    assert snapped == 2
    assert [times[2][1], times[3][0], times[5][1], times[6][0]] == pytest.approx([1.9, 2.2, 3.9, 4.2])
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(times, times[1:]))  # monotonic


def test_captions_respect_line_and_duration_limits():
    st = CaptionStyle(max_chars_per_line=20, max_lines=2, max_cue_s=3.0)
    ws, t = [], 0.0
    for i, w in enumerate(("Never plug a space heater into a power strip. It can overheat, melt the strip "
                           "and start a fire within minutes.").split()):
        ws.append({"w": w, "start": t, "end": t + 0.3})
        t += 0.35
    cues = build_cues(ws, st)
    assert all(len(line) <= 20 for c in cues for line in c["lines"])
    assert all(len(c["lines"]) <= 2 and c["end"] - c["start"] <= 3.0 + 0.8 for c in cues)
    assert " ".join(" ".join(c["lines"]) for c in cues).split() == [w["w"] for w in ws]
    srt = to_srt(cues)
    assert srt.startswith("1\n00:00:00,000 --> ") and "-->" in srt
