"""Timestamp stage: word and sentence timings for the narration, then script segmentation by time.

HeyGen returns one duration per segment, no word timestamps. Inside each segment the time is distributed
by character weight (speech) plus punctuation pauses, and sentence boundaries are then snapped to real
pauses found with FFmpeg silencedetect. `alignment_source` records which method produced the times.
"""
from __future__ import annotations

from pathlib import Path

from . import config  # noqa: F401
from .media import silences
from .util import atomic_write_json
from vf.textprep import clean_for_tts

END_PUNCT = ".!?"


def _ends_sentence(w: str) -> bool:
    return w.rstrip("\"')]}\u201d\u2019").endswith(tuple(END_PUNCT))


def _pause_weight(w: str) -> float:
    if _ends_sentence(w):
        return 7.0
    if w.rstrip("\"')]}").endswith((",", ";", ":", "\u2014", "-")):
        return 3.0
    return 1.0


def _estimate(words: list[str], a: float, b: float) -> list[tuple[float, float]]:
    """Distribute [a, b] over the words: speech weight = letters + 2, then a pause weight (none after the last)."""
    sp = [len(w) + 2.0 for w in words]
    pw = [_pause_weight(w) for w in words]
    if pw:
        pw[-1] = 0.0
    total = sum(sp) + sum(pw) or 1.0
    unit = max(0.0, b - a) / total
    out, t = [], a
    for s, p in zip(sp, pw):
        out.append((t, t + s * unit))
        t += (s + p) * unit
    return out


def align_chunk(words: list[str], a: float, b: float, sil: list[tuple[float, float]]) -> tuple[list, int]:
    """Times for one audio segment. `sil` are silent intervals in absolute seconds. Returns (times, snapped)."""
    # trim leading and trailing silence of the segment
    for s0, s1 in sil:
        if s0 <= a + 0.05 and s1 < b:
            a = max(a, s1)
        if s1 >= b - 0.05 and s0 > a:
            b = min(b, s0)
    est = _estimate(words, a, b)
    bounds = [i for i in range(len(words) - 1) if _ends_sentence(words[i])]
    cuts: list[tuple[int, float, float]] = []  # (last word index, speech end, next speech start)
    prev = a
    inner = [s for s in sil if s[0] > a + 0.05 and s[1] < b - 0.05]
    n_sent = len(bounds) + 1
    window = max(0.6, 0.35 * (b - a) / n_sent)
    for i in bounds:
        guess = (est[i][1] + est[i + 1][0]) / 2
        best = None
        for s0, s1 in inner:
            mid = (s0 + s1) / 2
            if s0 <= prev + 0.15 or abs(mid - guess) > window:
                continue
            if best is None or abs(mid - guess) < abs((best[0] + best[1]) / 2 - guess):
                best = (s0, s1)
        if best:
            cuts.append((i, best[0], best[1]))
            prev = best[1]
            inner = [s for s in inner if s[0] >= best[1]]
    # re-distribute words inside each block between snapped boundaries
    times: list[tuple[float, float]] = []
    start_i, start_t = 0, a
    for i, s0, s1 in cuts + [(len(words) - 1, b, b)]:
        times += _estimate(words[start_i:i + 1], start_t, s0)
        start_i, start_t = i + 1, s1
    return times, len(cuts)


def run(job) -> dict:
    d, prof = job.dir, job.profile
    sections = job.read("script/sections.json")["sections"]
    voice = job.read("audio/voice.json")
    words: list[tuple[str, int]] = []
    for si, s in enumerate(sections):
        words += [(w, si) for w in clean_for_tts(s["narration"], prof.script.strip_bracketed).split()]
    chunk_words = [c.split() for c in voice["chunks"]]
    segs = voice["segments"]
    if [w for cw in chunk_words for w in cw] != [w for w, _ in words] or len(chunk_words) != len(segs):
        job.log("Chunk text does not match the script words; aligning over the whole narration", level="WARN")
        chunk_words = [[w for w, _ in words]]
        segs = [{"start": segs[0]["start"], "end": segs[-1]["end"], "file": None}]
    out_words, k, snapped, boundaries = [], 0, 0, 0
    for cw, seg in zip(chunk_words, segs):
        f = d / seg["file"] if seg.get("file") else None
        sil = [(seg["start"] + s0, seg["start"] + s1) for s0, s1 in silences(f)] if f and Path(f).exists() else []
        times, n = align_chunk(cw, seg["start"], seg["end"], sil)
        snapped += n
        boundaries += sum(1 for w in cw[:-1] if _ends_sentence(w))
        for w, (t0, t1) in zip(cw, times):
            out_words.append({"i": k, "w": w, "start": round(t0, 4), "end": round(t1, 4), "sec": words[k][1]})
            k += 1
    # sentences: end at terminal punctuation or at a section change
    sentences, cur = [], []
    for j, w in enumerate(out_words):
        cur.append(w)
        nxt = out_words[j + 1] if j + 1 < len(out_words) else None
        if _ends_sentence(w["w"]) or nxt is None or nxt["sec"] != w["sec"]:
            sid = f"t{len(sentences) + 1:04d}"
            for x in cur:
                x["sent"] = sid
            sentences.append({"id": sid, "text": " ".join(x["w"] for x in cur), "start": cur[0]["start"],
                              "end": cur[-1]["end"], "section": cur[0]["sec"], "first_word": cur[0]["i"],
                              "last_word": cur[-1]["i"]})
            cur = []
    sec_times = []
    for si, s in enumerate(sections):
        ss = [x for x in sentences if x["section"] == si]
        if ss:
            sec_times.append({"id": s["id"], "index": si, "title": s["title"], "start": ss[0]["start"],
                              "end": ss[-1]["end"], "duration_s": round(ss[-1]["end"] - ss[0]["start"], 3),
                              "words": s["words"]})
    source = "silence_snapped_estimate" if snapped else "proportional_estimate"
    atomic_write_json(d / "timeline" / "words.json", {"alignment_source": source, "words": out_words})
    atomic_write_json(d / "timeline" / "sentences.json", {
        "alignment_source": source, "duration_s": voice["duration_s"], "sentences": sentences,
        "sections": sec_times, "sentence_boundaries": boundaries, "snapped_to_pauses": snapped,
        "note": "Word times are estimates inside each narration segment; sentence boundaries snapped to "
                "detected pauses where possible. Not forced alignment."})
    return {"words": len(out_words), "sentences": len(sentences), "alignment_source": source,
            "snapped": f"{snapped}/{boundaries}"}
