"""Export stage: YouTube chapters, production report (fixtures, placeholders, costs, QC, timings), secret scan."""
from __future__ import annotations

import json

from . import config  # noqa: F401
from .util import atomic_write_json, atomic_write_text, fmt_ts, read_json, utcnow
from vf.config import secret_values


def chapters(manifest: dict) -> tuple[list[dict], str | None]:
    """First chapter at 0:00, each at least 10 s (YouTube rules); shorter ones merge into the previous one."""
    out = []
    for s in manifest["scenes"]:
        if s["section_start"] or not out:
            out.append({"start": 0.0 if not out else s["start"], "title": s["section_title"]})
    total = manifest["stats"]["frames"] / manifest["fps"]
    merged = []
    for i, c in enumerate(out):
        end = out[i + 1]["start"] if i + 1 < len(out) else total
        if merged and end - c["start"] < 10:
            continue
        if merged and c["start"] - merged[-1]["start"] < 10:
            merged[-1]["title"] += f" / {c['title']}"
            continue
        merged.append(dict(c))
    note = None if len(merged) >= 3 else "YouTube shows chapters only with 3 or more (each at least 10 s)"
    return merged, note


def run(job) -> dict:
    d, prof, pid = job.dir, job.profile, job.project["id"]
    m = job.read("timeline/manifest.json")
    qc = job.read("render/qc.json")
    sections = read_json(d / "script" / "sections.json", {})
    voice = read_json(d / "audio" / "voice.json", {})
    sent = read_json(d / "timeline" / "sentences.json", {})
    gfx = read_json(d / "graphics" / "graphics.json", {})
    chaps, chap_note = chapters(m)
    atomic_write_text(d / "exports" / "chapters.txt", "".join(f"{fmt_ts(c['start'])} {c['title']}\n" for c in chaps))
    costs = job.store.costs(pid)
    by_cat: dict = {}
    for c in costs:
        by_cat.setdefault(c["category"], {"usd": 0.0, "calls": 0, "cache_hits": 0})
        by_cat[c["category"]]["usd"] += c["usd"] if not c["cache_hit"] else 0
        by_cat[c["category"]]["calls"] += 0 if c["cache_hit"] else 1
        by_cat[c["category"]]["cache_hits"] += c["cache_hit"]
    fixtures = sorted({f"{c['category']}:{c['provider']}" for c in costs if c["fixture"]})
    placeholders: dict = {}
    image_track = m.get("image_track")
    if image_track:
        pending_images = sum(not slot["filled"] for slot in image_track)
        if pending_images:
            placeholders["broll_image"] = pending_images
    for s in m["scenes"]:
        if s["asset"]["status"] == "placeholder" and (not image_track or s["type"] == "talking_head"):
            placeholders[s["type"]] = placeholders.get(s["type"], 0) + 1
    stages = [{"stage": r["stage"], "status": r["status"], "elapsed_s": r["elapsed_s"], "attempts": r["attempts"],
               "summary": json.loads(r["summary"]) if r["summary"] else None} for r in job.store.stages(pid)]
    avatar_costs = read_json(d / "exports" / "avatar_costs.json", {}) or {}
    avatar_usd = avatar_costs.get("estimated_compute_usd", 0)
    if avatar_costs:
        by_cat["avatar_gpu"] = {"usd": avatar_usd, "calls": avatar_costs["entries"], "cache_hits": 0}
    report = {
        "project_id": pid, "channel_id": prof.id, "channel_name": prof.name, "topic": job.project["topic"],
        "generated_at": utcnow(), "final_video": f"exports/{pid}.mp4",
        "duration_s": round(m["stats"]["frames"] / m["fps"], 3), "resolution": f"{m['width']}x{m['height']}",
        "fps": m["fps"], "fixture_used": bool(fixtures) or bool(voice.get("fixture")), "fixtures": fixtures,
        "placeholders": placeholders, "placeholder_scenes_total": sum(placeholders.values()),
        "providers": {"llm": sections.get("llm_provider"), "script_source": sections.get("source"),
                      "tts": voice.get("provider"), "image": prof.providers.image, "graphics": gfx.get("engine")},
        "script": {"words": sections.get("words"), "target_words": sections.get("target_words"),
                   "sections": len(sections.get("sections", [])), "warnings": sections.get("warnings", [])},
        "narration": {k: voice.get(k) for k in ("duration_s", "words", "wpm_actual", "target_s", "duration_vs_target")},
        "alignment_source": sent.get("alignment_source"), "scene_stats": m["stats"],
        "chapters": chaps, "chapters_note": chap_note,
        "costs": {"total_usd": round(sum(v["usd"] for v in by_cat.values()), 4), "by_category": by_cat,
                  "budget_usd": prof.budget.max_usd_per_video,
                  "avatar_modal": avatar_costs,
                  "note": "Estimates from the channel profile and Modal ledger; check provider invoices."},
        "qc": qc["checks"], "qc_note": qc["note"], "stages": stages,
        "replace_placeholders": "Put files in replacements/<scene_id>.mp4|.png and run the project again; "
                                "see exports/avatar_jobs.json and exports/ai_video_jobs.json.",
    }
    secrets = secret_values()
    hits = []
    for p in list((d / "exports").glob("*")) + list((d / "logs").glob("*")):
        if p.is_file() and p.suffix.lower() in (".json", ".txt", ".srt", ".log"):
            t = p.read_text(encoding="utf-8", errors="ignore")
            hits += [p.name for s in secrets if s in t]
    report["secret_scan"] = {"pass": not hits, "files_with_secrets": sorted(set(hits))}
    atomic_write_json(d / "exports" / "production_report.json", report)
    if hits:
        raise RuntimeError(f"Secret scan found configured key values in: {sorted(set(hits))}")
    return {"fixture_used": report["fixture_used"], "placeholders": report["placeholder_scenes_total"],
            "chapters": len(chaps), "cost_usd": report["costs"]["total_usd"],
            "qc_passed": sum(c["pass"] for c in qc["checks"]), "qc_total": len(qc["checks"])}
