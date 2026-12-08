"""Captions stage: SRT (export) and ASS (burn-in) from the word timeline."""
from __future__ import annotations

from . import config  # noqa: F401
from .timing import _ends_sentence
from .util import atomic_write_text


def build_cues(words: list[dict], style) -> list[dict]:
    """Group words into cues: <= max_lines lines of <= max_chars_per_line, <= max_cue_s, break at sentence ends."""
    cues, cur, lines, line = [], [], [], ""

    def close():
        nonlocal cur, lines, line
        if cur:
            all_lines = lines + ([line] if line else [])
            cues.append({"start": cur[0]["start"], "end": cur[-1]["end"], "lines": all_lines})
        cur, lines, line = [], [], ""

    for w in words:
        word = w["w"]
        if cur and w["end"] - cur[0]["start"] > style.max_cue_s:
            close()
        trial = f"{line} {word}".strip()
        if len(trial) > style.max_chars_per_line and line:
            if len(lines) + 1 >= style.max_lines:
                close()
                line = word
            else:
                lines.append(line)
                line = word
        else:
            line = trial
        cur.append(w)
        if _ends_sentence(word) and w["end"] - cur[0]["start"] >= 1.0:
            close()
    close()
    for i, c in enumerate(cues):  # minimum display time without overlapping the next cue
        nxt = cues[i + 1]["start"] if i + 1 < len(cues) else c["end"] + style.min_cue_s
        c["end"] = max(c["end"], min(c["start"] + style.min_cue_s, nxt - 0.02))
    return cues


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ass_time(t: float) -> str:
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_color(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}".upper()


def to_srt(cues: list[dict]) -> str:
    return "".join(f"{i}\n{_srt_time(c['start'])} --> {_srt_time(c['end'])}\n" + "\n".join(c["lines"]) + "\n\n"
                   for i, c in enumerate(cues, 1))


def to_ass(cues: list[dict], style, width: int, height: int) -> str:
    k = height / 1080
    head = ("[Script Info]\nScriptType: v4.00+\nWrapStyle: 2\nScaledBorderAndShadow: yes\n"
            f"PlayResX: {width}\nPlayResY: {height}\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
            "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
            "MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Default,{style.font},{round(style.font_size * k)},{_ass_color(style.text_color)},&H000000FF,"
            f"{_ass_color(style.outline_color)},&H64000000,-1,0,0,0,100,100,0,0,1,{style.outline * k:.1f},"
            f"{1.2 * k:.1f},2,{round(80 * k)},{round(80 * k)},{round(style.margin_bottom * k)},1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    ev = "".join(f"Dialogue: 0,{_ass_time(c['start'])},{_ass_time(c['end'])},Default,,0,0,0,,"
                 + "\\N".join(x.replace("{", "(").replace("}", ")") for x in c["lines"]) + "\n" for c in cues)
    return head + ev


def run(job) -> dict:
    prof, d = job.profile, job.dir
    words = job.read("timeline/words.json")["words"]
    st = prof.style.captions
    cues = build_cues(words, st)
    atomic_write_text(d / "exports" / "captions.srt", to_srt(cues))
    atomic_write_text(d / "graphics" / "captions.ass", to_ass(cues, st, prof.render.width, prof.render.height))
    longest = max((len(x) for c in cues for x in c["lines"]), default=0)
    return {"cues": len(cues), "burn_in": st.enabled and st.burn_in, "longest_line": longest}
