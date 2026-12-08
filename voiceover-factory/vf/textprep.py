from __future__ import annotations

import re

_STOP = {"a", "an", "the", "of", "to", "and", "or", "in", "on", "for", "with", "your", "you",
         "is", "are", "how", "what", "why", "do", "does", "that", "this", "it", "at", "by"}


def normalize_topic(topic: str) -> str:
    words = re.sub(r"[^\w\s]", " ", topic.lower()).split()
    return " ".join(w for w in words if w not in _STOP)


def clean_for_tts(text: str, strip_bracketed: bool = True) -> str:
    """Make a saved script safe to send to the speech endpoint.

    The saved script.txt is never modified; only the text sent to HeyGen is cleaned.
    Heading lines (starting with '#') are dropped, Markdown emphasis and list markers are removed,
    and bracketed text such as [laughs] is removed unless strip_bracketed is False.
    """
    text = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in text.split("\n"):
        if re.match(r"^\s{0,3}#{1,6}\s", line):
            continue
        line = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", line)
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"\[([^\]]+)\]\((?:[^)]+)\)", r"\1", text)  # [label](url) -> label
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    text = re.sub(r"(?<!\w)([*_])(.+?)\1(?!\w)", r"\2", text)
    text = text.replace("`", "")
    if strip_bracketed:
        text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def word_count(text: str) -> int:
    return len(text.split())


def _split_sentences(par: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", par.strip())
    return [p for p in parts if p]


def _hard_split(s: str, max_chars: int) -> list[str]:
    out, cur = [], ""
    for w in s.split():
        if cur and len(cur) + 1 + len(w) > max_chars:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        out.append(cur)
    return out


def split_text(text: str, max_chars: int) -> list[str]:
    """Split at natural boundaries: paragraphs first, then sentences, then words.

    Paragraphs are packed greedily so there are as few segments as possible (fewer joins, more
    consistent voice). Every segment is <= max_chars. Order is preserved.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for p in paragraphs:
        p = re.sub(r"\s*\n\s*", " ", p)
        if len(p) <= max_chars:
            units.append(p)
            continue
        cur = ""
        for s in _split_sentences(p):
            pieces = [s] if len(s) <= max_chars else _hard_split(s, max_chars)
            for piece in pieces:
                if cur and len(cur) + 1 + len(piece) > max_chars:
                    units.append(cur)
                    cur = piece
                else:
                    cur = f"{cur} {piece}".strip()
        if cur:
            units.append(cur)
    segments: list[str] = []
    cur = ""
    for u in units:
        if cur and len(cur) + 2 + len(u) > max_chars:
            segments.append(cur)
            cur = u
        else:
            cur = f"{cur}\n\n{u}" if cur else u
    if cur:
        segments.append(cur)
    return segments
