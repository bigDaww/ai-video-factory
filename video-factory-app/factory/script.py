"""Script stage: research + LLM script (vf prompts and providers), split into chapters.

Chapters are marked by `## Title` lines. vf's clean_for_tts drops heading lines, so titles are never spoken.
"""
from __future__ import annotations

import re

from . import config  # noqa: F401
from .providers import llm_call, make_llm
from .util import NeedsInput, atomic_write_json, atomic_write_text, utcnow
from vf.llm import END, START, LLMError, extract_script
from vf.pipeline import build_prompts
from vf.research import ResearchError, run_research
from vf.textprep import clean_for_tts, word_count

SECTION_RULE = (
    "Structure (exception to the format rule above): begin every major section with its own line "
    "`## <chapter title, at most 6 words>`. These heading lines are shown on screen, never read aloud. "
    "Use {n} sections. The first section is the hook; the last section wraps up."
)
# R2.4: the host must not invent personal experiences or credentials.
FIRST_PERSON = re.compile(r"\b(when I was|I remember|my (?:wife|husband|kids?|son|daughter|dad|mom|mother|father)|"
                          r"as an? (?:electrician|engineer|doctor|nurse|lawyer|expert)|in my (?:\d+ )?years|"
                          r"I(?:'ve| have) (?:personally|seen|worked))\b", re.I)


def parse_sections(script: str, target_words: int) -> list[dict]:
    sections, title, buf = [], None, []

    def flush():
        text = "\n\n".join(p.strip() for p in "\n".join(buf).split("\n\n") if p.strip())
        if text:
            sections.append({"title": title or f"Part {len(sections) + 1}", "narration": text})

    for line in script.replace("\r\n", "\n").split("\n"):
        m = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if m:
            flush()
            title, buf = m.group(1).strip().strip("*_"), []
        else:
            buf.append(line)
    flush()
    if len(sections) <= 1 and sections:  # no headings: group paragraphs into ~6 chapters
        paras = [p for p in sections[0]["narration"].split("\n\n") if p.strip()]
        per = max(1, round(len(paras) / max(1, min(6, len(paras)))))
        sections = [{"title": f"Part {i // per + 1}", "narration": "\n\n".join(paras[i:i + per])}
                    for i in range(0, len(paras), per)]
    for i, s in enumerate(sections):
        s["id"] = f"s{i + 1:02d}"
        s["words"] = word_count(clean_for_tts(s["narration"]))
    return sections


def run(job) -> dict:
    p, prof, d = job.project, job.profile, job.dir
    ch = prof.script
    imported = d / "inputs" / "script.txt"
    sources: list = []
    info: dict = {"source": "generated"}
    if imported.exists():
        script = imported.read_text(encoding="utf-8")
        info = {"source": "imported", "llm_provider": "none"}
    else:
        if prof.providers.llm == "channel" and ch.llm.provider == "manual":
            raise NeedsInput(f"Channel uses the manual script provider. Put the script in {imported} and run again.")
        if prof.providers.llm == "channel" and not ch.instructions.strip():
            raise NeedsInput(f"Channel '{prof.id}' has no script instructions (script.instructions in its profile).")
        try:
            sources = run_research(p["topic"], ch.research)
        except ResearchError as e:
            raise RuntimeError(f"Research failed: {e}") from None
        llm = make_llm(prof)
        system, user = build_prompts(ch, p["topic"], sources)
        n_sections = max(3, min(12, round(ch.video_minutes)))
        user += "\n\n" + SECTION_RULE.format(n=f"about {n_sections}")
        job.log(f"Generating script with {llm.name} (target {ch.target_words} words, {len(sources)} sources)")
        calls = 0

        def ask(prompt: str) -> tuple[str, bool]:
            nonlocal calls
            calls += 1
            job.budget_check(prof.providers.llm_cost_per_call_usd, "LLM call")
            try:
                raw = llm_call(llm, system or "You write YouTube narration scripts.", prompt)
            except LLMError as e:
                raise RuntimeError(f"Script generation failed: {e}") from None
            job.cost("llm", llm.name, usd=prof.providers.llm_cost_per_call_usd, units=1, unit="call",
                     fixture=getattr(llm, "fixture", False), free=prof.providers.llm_cost_per_call_usd == 0)
            return extract_script(raw)

        script, found = ask(user)
        target, revisions = ch.target_words, 0
        while revisions < 2 and script and not (0.8 * target <= word_count(clean_for_tts(script)) <= 1.25 * target):
            n = word_count(clean_for_tts(script))
            direction = "expand it" if n < target else "tighten it"
            job.log(f"Draft has {n} words (target {target}); asking for a revision to {direction}")
            script, found = ask(f"{user}\n\nHere is your previous draft ({n} words). Revise it to land near {target} "
                                f"words: {direction}, keep the `## ` section headings, topic, structure and voice. "
                                f"Return the full revised narration.\n\n{START}\n{script}\n{END}")
            revisions += 1
        if not script.strip():
            raise RuntimeError("LLM returned an empty script")
        info.update(llm_provider=llm.name, llm_model=ch.llm.model, revisions=revisions, markers_found=found,
                    llm_calls=calls, fixture=getattr(llm, "fixture", False))
    sections = parse_sections(script, ch.target_words)
    if not sections:
        raise RuntimeError("Script is empty")
    words = sum(s["words"] for s in sections)
    warnings = [f"Possible invented personal experience or credential: '{m.group(0)}'"
                for m in FIRST_PERSON.finditer(script)]
    for w in warnings:
        job.log(w, level="WARN")
    atomic_write_text(d / "script" / "script.txt", script.strip() + "\n")
    atomic_write_json(d / "script" / "sections.json", {"topic": p["topic"], "sections": sections, "words": words,
                                                        "target_words": ch.target_words, "warnings": warnings, **info})
    atomic_write_json(d / "script" / "research_sources.json",
                      {"mode": ch.research.mode, "topic": p["topic"], "retrieved_at": utcnow(),
                       "sources": [s.to_dict() for s in sources]})
    return {"sections": len(sections), "words": words, "target_words": ch.target_words, "warnings": len(warnings),
            **{k: v for k, v in info.items() if k in ("source", "llm_provider", "revisions", "fixture")}}
