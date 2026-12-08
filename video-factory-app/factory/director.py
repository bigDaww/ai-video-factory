"""Plan stage: scenes from narration timing (never fixed intervals).

1. Units = sentences; sentences longer than the B-roll maximum are split at word edges (prefer commas).
2. Talking-head blocks are placed at the hook, the conclusion and section openings (then inside long B-roll
   runs) until the channel's talking-head share is met within tolerance; blocks respect min/max length.
3. Remaining runs are partitioned into B-roll scenes by dynamic programming (target the middle of the
   allowed range, penalise lengths outside it).
4. Boundaries are snapped to the frame grid, so scenes are contiguous and the last one ends with the audio.
5. B-roll kinds (image / AI video / graphic) follow the channel's shares; facts with numbers prefer graphics.
"""
from __future__ import annotations

import json
import math
import re

from . import config  # noqa: F401
from .providers import llm_call, make_llm
from .util import atomic_write_json

NUM = re.compile(r"\b\d[\d,.]*\s*(?:%|percent|out of \d+|times|years?|hours?|minutes?|seconds?|dollars?|watts?|"
                 r"volts?|amps?|degrees?|\w+)?", re.I)


def _units(sentences: list[dict], words: list[dict], max_len: float) -> list[dict]:
    units = []
    for s in sentences:
        ws = words[s["first_word"]: s["last_word"] + 1]
        dur = s["end"] - s["start"]
        if dur <= max_len - 1.0 or len(ws) < 4:  # leave room for the pause that follows the sentence
            units.append({"start": s["start"], "end": s["end"], "text": s["text"], "section": s["section"],
                          "sentences": [s["id"]]})
            continue
        pieces = math.ceil(dur / (0.6 * max_len))
        cut_idx, last = [], 0
        for p in range(1, pieces):
            target = s["start"] + dur * p / pieces
            cands = [j for j in range(last + 2, len(ws) - 2)]
            if not cands:
                break
            j = min(cands, key=lambda j: abs(ws[j]["end"] - target) - (0.6 if ws[j]["w"].endswith(",") else 0))
            cut_idx.append(j)
            last = j
        a = 0
        for j in cut_idx + [len(ws) - 1]:
            part = ws[a:j + 1]
            units.append({"start": part[0]["start"], "end": part[-1]["end"], "text": " ".join(w["w"] for w in part),
                          "section": s["section"], "sentences": [s["id"]]})
            a = j + 1
    for i, u in enumerate(units):
        u["section_start"] = i == 0 or units[i - 1]["section"] != u["section"]
    return units


def _partition(durs: list[float], lo: float, hi: float) -> list[tuple[int, int]]:
    """Split a run of unit durations into consecutive groups as close to (lo+hi)/2 as possible."""
    n, target = len(durs), (lo + hi) / 2
    pre = [0.0]
    for x in durs:
        pre.append(pre[-1] + x)

    def cost(i, j):
        d = pre[j] - pre[i]
        return (d - target) ** 2 / target + (1000 * (lo - d) if d < lo else 0) + (1000 * (d - hi) if d > hi else 0)

    best, back = [0.0] + [math.inf] * n, [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j):
            c = best[i] + cost(i, j)
            if c < best[j]:
                best[j], back[j] = c, i
    out, j = [], n
    while j > 0:
        out.append((back[j], j))
        j = back[j]
    return out[::-1]


def target_talking_head_ratio(total, mix):
    if total and mix.talking_head_max_clips is not None:
        return min(mix.talking_head_ratio, mix.talking_head_max_clips * mix.talking_head_max_s / total)
    return mix.talking_head_ratio


def place_talking_head(durs: list[float], section_starts: list[int], total: float, mix) -> list[int]:
    """Return block id per unit (-1 = B-roll)."""
    n = len(durs)
    block = [-1] * n
    need, tol = target_talking_head_ratio(total, mix) * total, mix.tolerance * total
    amin, amax, bmin = mix.talking_head_min_s, mix.talking_head_max_s, mix.broll_min_s
    if need <= 0 or n == 0:
        return block
    got, nb = 0.0, 0

    def run_before(i):
        t, j = 0.0, i - 1
        while j >= 0 and block[j] < 0:
            t, j = t + durs[j], j - 1
        return t, j < 0

    def grow(i):
        nonlocal got, nb
        if block[i] >= 0 or (mix.talking_head_max_clips is not None and nb >= mix.talking_head_max_clips):
            return 0.0
        before, at_start = run_before(i)
        if 0 < before < bmin and not at_start:  # would leave a sliver of B-roll; start earlier instead
            while i > 0 and block[i - 1] < 0 and before > 0:
                i -= 1
                before -= durs[i]
        j, dur = i, 0.0
        while j < n and block[j] < 0:
            nd = dur + durs[j]
            if dur >= amin and (nd > amax or nd > need - got + tol / 2 or (j > i and j in section_starts)):
                break
            if nd > amax and dur > 0:
                break
            dur, j = nd, j + 1
        after = 0.0
        k = j
        while k < n and block[k] < 0:
            after, k = after + durs[k], k + 1
        if 0 < after < bmin and dur + after <= amax:  # absorb a sliver after the block
            dur, j = dur + after, k
        if dur < amin and not (j == n and i == 0):
            return 0.0
        for x in range(i, j):
            block[x] = nb
        nb += 1
        got += dur
        return dur

    pri = ([0] if mix.hook_talking_head else []) + ([section_starts[-1]] if len(section_starts) > 1 else [])
    pri += [s for s in section_starts if s not in pri]
    for i in pri:
        if got >= need - tol / 2 or nb == mix.talking_head_max_clips:
            break
        grow(i)
    for _ in range(200):  # fill inside the longest B-roll runs
        if got >= need - tol / 2 or nb == mix.talking_head_max_clips:
            break
        runs, i = [], 0
        while i < n:
            if block[i] < 0:
                j = i
                while j < n and block[j] < 0:
                    j += 1
                runs.append((sum(durs[i:j]), i, j))
                i = j
            else:
                i += 1
        runs = [r for r in runs if r[0] >= amin + 2 * bmin]
        if not runs:
            break
        length, i, j = max(runs)
        t, k = 0.0, i
        while k < j and t + durs[k] < (length - amin) / 2:
            t, k = t + durs[k], k + 1
        if not grow(k):
            break
    while got > need + tol / 2:  # trim the longest block from its end
        blocks = {}
        for i, b in enumerate(block):
            if b >= 0:
                blocks.setdefault(b, []).append(i)
        cand = [v for v in blocks.values() if len(v) > 1 and sum(durs[x] for x in v[:-1]) >= amin]
        if not cand:
            break
        v = max(cand, key=lambda v: sum(durs[x] for x in v))
        block[v[-1]] = -1
        got -= durs[v[-1]]
    return block


def _keyword(text: str) -> str:
    m = NUM.search(text)
    if m and len(m.group(0).strip()) > 1:
        return m.group(0).strip().rstrip(".,")[:32]
    words = re.sub(r"[^\w\s'-]", "", text).split()
    return " ".join(words[:5])[:32]


def heuristic_prompt(text: str, topic: str, style) -> str:
    return (f"B-roll for a YouTube video about \u201c{topic}\u201d. Show: {text.strip()[:300]} "
            f"Style: {style.image_style_prompt}.")


def _llm_prompts(job, scenes: list[dict]) -> dict[str, str]:
    """One LLM call proposing a visual prompt per B-roll scene. Timing is never taken from the LLM."""
    items = [{"id": s["id"], "kind": s["type"], "narration": s["text"][:400]} for s in scenes if s["type"] != "talking_head"]
    if not items:
        return {}
    llm = make_llm(job.profile)
    job.budget_check(job.profile.providers.llm_cost_per_call_usd, "LLM visual planning")
    raw = llm_call(llm, "You are a video director. Reply with JSON only.",
                   "For each scene write one concrete, filmable visual description (subject, action, setting, "
                   "camera, lighting) that illustrates the narration without on-screen text. Reply with a JSON "
                   'array of {"id": ..., "visual": ...}.\n\n' + json.dumps(items, ensure_ascii=False))
    job.cost("llm", llm.name, usd=job.profile.providers.llm_cost_per_call_usd, units=1, unit="call",
             fixture=getattr(llm, "fixture", False))
    try:
        data = json.loads(raw[raw.index("["): raw.rindex("]") + 1])
        return {str(x["id"]): str(x["visual"]) for x in data if x.get("id") and x.get("visual")}
    except (ValueError, KeyError, TypeError):
        job.log("Visual planner returned no usable JSON; using heuristic prompts", level="WARN")
        return {}


def plan(sentences: list[dict], words: list[dict], sections: list[dict], total: float, profile, topic: str) -> dict:
    mix, fps, style = profile.mix, profile.render.fps, profile.style
    units = _units(sentences, words, mix.broll_max_s)
    cuts = [0.0] + [max(units[i - 1]["end"], units[i]["start"] - 0.1) for i in range(1, len(units))] + [total]
    durs = [cuts[i + 1] - cuts[i] for i in range(len(units))]
    starts = [i for i, u in enumerate(units) if u["section_start"]]
    block = place_talking_head(durs, starts, total, mix)
    # group units into scenes
    groups, i = [], 0
    while i < len(units):
        if block[i] >= 0:
            j = i
            while j < len(units) and block[j] == block[i]:
                j += 1
            groups.append(("talking_head", i, j))
        else:
            j = i
            while j < len(units) and block[j] < 0:
                j += 1
            for a, b in _partition(durs[i:j], mix.broll_min_s, mix.broll_max_s):
                groups.append(("broll", i + a, i + b))
        i = j
    # A B-roll sliver shorter than the minimum next to a talking-head scene joins that scene when it fits.
    gdur = lambda g: cuts[g[2]] - cuts[g[1]]  # noqa: E731
    merged = True
    while merged:
        merged = False
        for k, g in enumerate(groups):
            if g[0] != "broll" or gdur(g) >= mix.broll_min_s:
                continue
            for nb in (k - 1, k + 1):
                if 0 <= nb < len(groups) and groups[nb][0] == "talking_head" and \
                        gdur(groups[nb]) + gdur(g) <= mix.talking_head_max_s:
                    lo, hi = min(k, nb), max(k, nb)
                    groups[lo:hi + 1] = [("talking_head", groups[lo][1], groups[hi][2])]
                    merged = True
                    break
            if merged:
                break
    total_frames = round(total * fps)
    scenes = []
    for n, (kind, a, b) in enumerate(groups):
        f0 = round(cuts[a] * fps) if n else 0
        f1 = round(cuts[b] * fps) if b < len(units) else total_frames
        us = units[a:b]
        scenes.append({"id": f"sc{n + 1:03d}", "index": n, "type": kind, "start_frame": f0, "end_frame": f1,
                       "text": " ".join(u["text"] for u in us), "section": us[0]["section"],
                       "section_start": us[0]["section_start"],
                       "sentence_ids": sorted({s for u in us for s in u["sentences"]})})
    for s in scenes:
        s["frames"] = s["end_frame"] - s["start_frame"]
        s["start"], s["end"] = round(s["start_frame"] / fps, 4), round(s["end_frame"] / fps, 4)
        s["duration"] = round(s["frames"] / fps, 4)
        s["section_title"] = sections[s["section"]]["title"]
    # B-roll kinds by share
    shares = {"broll_image": mix.image_share, "broll_ai_video": mix.ai_video_share, "graphic": mix.graphic_share}
    tot = sum(shares.values())
    shares = {k: v / tot for k, v in shares.items()}
    assigned = dict.fromkeys(shares, 0.0)
    br_total = 0.0
    for s in scenes:
        if s["type"] != "broll":
            continue
        br_total += s["duration"]
        deficit = {k: shares[k] * br_total - assigned[k] for k in shares if shares[k] > 0}
        if NUM.search(s["text"]) and any(ch.isdigit() for ch in s["text"]) and shares["graphic"] > 0 \
                and deficit.get("graphic", 0) > -0.5 * s["duration"]:
            kind = "graphic"
        else:
            kind = max(deficit, key=deficit.get)
        s["type"] = kind
        assigned[kind] += s["duration"]
    # direction, prompts and overlays
    host, first_th = profile.host, True
    last_sec = len(sections) - 1
    for s in scenes:
        s["overlays"] = []
        if s["type"] == "talking_head":
            s["host"] = host.id
            s["acting"] = {
                "emotion": "energetic, curious" if s["section"] == 0 else "warm, reassuring" if s["section"] == last_sec
                else "calm, explanatory", "intensity": 0.7 if s["section"] == 0 else 0.5, "eye_contact": True,
                "framing": "medium close-up, 16:9", "gesture": "natural hand gestures", "head_movement": "natural",
                "reference_images": host.reference_images, "reference_videos": host.reference_videos}
            if first_th and style.lower_third:
                s["overlays"].append({"type": "lower_third", "text": host.name, "sub": host.title or profile.name,
                                      "at": 0.6, "duration": round(min(4.5, s["duration"] - 0.8), 2)})
            first_th = False
        else:
            s["visual_prompt"] = heuristic_prompt(s["text"], topic, style)
            if s["type"] == "graphic":
                s["headline"] = _keyword(s["text"])
            elif style.keyword_callouts and s["type"] == "broll_image" and any(c.isdigit() for c in s["text"]):
                s["overlays"].append({"type": "keyword", "text": _keyword(s["text"]), "sub": "",
                                      "at": 0.4, "duration": round(min(3.0, s["duration"] - 0.6), 2)})
        if style.chapter_cards and s["section_start"] and s["section"] > 0:
            s["overlays"].append({"type": "chapter", "text": s["section_title"], "sub": "", "at": 0.2,
                                  "duration": round(min(3.2, s["duration"] - 0.4), 2)})
        s["overlays"] = [o for o in s["overlays"] if o["duration"] >= 1.0]
    th = sum(s["duration"] for s in scenes if s["type"] == "talking_head")
    exceptions = []
    for k, s in enumerate(scenes):
        lo, hi = ((mix.talking_head_min_s, mix.talking_head_max_s) if s["type"] == "talking_head"
                  else (mix.broll_min_s, mix.broll_max_s))
        if not (lo - 0.05 <= s["duration"] <= hi + 0.05):
            exceptions.append({"scene": s["id"], "type": s["type"], "duration": s["duration"],
                               "allowed": [lo, hi], "final_scene": k == len(scenes) - 1})
    ratio = th / total if total else 0
    target = target_talking_head_ratio(total, mix)
    ratio_ok = (ratio <= target + mix.tolerance + 1e-9 if mix.talking_head_max_clips is not None
                else abs(ratio - target) <= mix.tolerance + 1e-9)
    return {"scenes": scenes, "stats": {
        "duration_s": round(total, 3), "frames": total_frames, "fps": fps, "scenes": len(scenes),
        "talking_head_s": round(th, 3), "talking_head_ratio": round(ratio, 4),
        "target_ratio": target, "ratio_ok": ratio_ok,
        "by_type": {t: sum(1 for s in scenes if s["type"] == t) for t in
                    ("talking_head", "broll_image", "broll_ai_video", "graphic")},
        "length_exceptions": exceptions}}


def run(job) -> dict:
    sent = job.read("timeline/sentences.json")
    words = job.read("timeline/words.json")["words"]
    sections = job.read("script/sections.json")["sections"]
    result = plan(sent["sentences"], words, sections, sent["duration_s"], job.profile, job.project["topic"])
    if job.profile.providers.planner == "llm":
        prompts = _llm_prompts(job, result["scenes"])
        for s in result["scenes"]:
            if s["id"] in prompts:
                s["visual_prompt"] = f"{prompts[s['id']]} Style: {job.profile.style.image_style_prompt}."
    st = result["stats"]
    if not st["ratio_ok"]:
        job.log(f"Talking-head share {st['talking_head_ratio']:.1%} is outside {st['target_ratio']:.0%} "
                f"\u00b1 {job.profile.mix.tolerance:.0%} (the narration is too short or sections too few)", level="WARN")
    atomic_write_json(job.dir / "timeline" / "plan.json", result)
    return {k: st[k] for k in ("scenes", "talking_head_ratio", "ratio_ok", "by_type")} | {
        "length_exceptions": len(st["length_exceptions"])}
