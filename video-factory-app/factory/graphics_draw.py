"""Deterministic still graphics drawn with Pillow: labelled placeholders, mock images, graphic cards and
transparent overlay PNGs (chapter titles, lower thirds, keyword callouts) for the FFmpeg graphics path."""
from __future__ import annotations

import hashlib
import os
import textwrap
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_FONT_FILES = {
    "regular": ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf"],
    "bold": ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/Library/Fonts/Arial Bold.ttf"],
}


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for f in _FONT_FILES["bold" if bold else "regular"]:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size=size)


def hex_rgb(h: str, alpha: int | None = None) -> tuple:
    h = h.lstrip("#")
    rgb = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    return rgb + ((alpha,) if alpha is not None else ())


def _wrap(draw: ImageDraw.ImageDraw, text: str, fnt, max_w: int, max_lines: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=fnt) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
        if len(lines) == max_lines:
            break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    if len(lines) == max_lines and " ".join(lines) != " ".join(words):
        lines[-1] = lines[-1].rstrip(".,;:") + "…"
    return lines


def _save(img: Image.Image, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    img.save(tmp, "PNG")
    os.replace(tmp, out)
    return out


def placeholder(out: Path, w: int, h: int, *, label: str, scene_id: str, start: float, end: float,
                text: str, detail: str = "") -> Path:
    """A frame nobody can mistake for finished footage: hazard border, big label, timing and narration."""
    img = Image.new("RGB", (w, h), (28, 28, 32))
    d = ImageDraw.Draw(img)
    band = max(8, h // 28)
    step = band * 2
    for x in range(-h, w + h, step):  # diagonal hazard stripes around the frame
        d.polygon([(x, 0), (x + band, 0), (x + band - band, band), (x - band, band)], fill=(255, 196, 0))
        d.polygon([(x, h - band), (x + band, h - band), (x, h), (x - band, h)], fill=(255, 196, 0))
    d.rectangle([0, band, band // 2, h - band], fill=(255, 196, 0))
    d.rectangle([w - band // 2, band, w, h - band], fill=(255, 196, 0))
    big, mid, small = font(max(14, h // 11), True), font(max(10, h // 24), True), font(max(9, h // 30))
    y = int(h * 0.16)
    for line in _wrap(d, label, big, int(w * 0.88), 2):
        d.text((w / 2, y), line, font=big, fill=(255, 196, 0), anchor="ma")
        y += int(h / 9.5)
    info = f"{scene_id}  |  {start:.2f}s - {end:.2f}s  |  {end - start:.2f} s"
    d.text((w / 2, y + h // 40), info, font=mid, fill=(255, 255, 255), anchor="ma")
    y += int(h * 0.11)
    for line in _wrap(d, f"\u201c{text}\u201d", small, int(w * 0.8), 4):
        d.text((w / 2, y), line, font=small, fill=(210, 210, 210), anchor="ma")
        y += int(h / 22)
    if detail:
        y += h // 50
        for line in _wrap(d, detail, small, int(w * 0.8), 3):
            d.text((w / 2, y), line, font=small, fill=(150, 200, 255), anchor="ma")
            y += int(h / 22)
    # Top band: captions and lower thirds occupy the bottom of the frame and would hide this hint.
    d.text((w / 2, band + h // 40), "Replace: python -m factory replace --project <id> --scene " + scene_id
           + " --file <clip>", font=small, fill=(160, 160, 160), anchor="ma")
    return _save(img, out)


def mock_image(prompt: str, out: Path, w: int, h: int) -> Path:
    """Test-fixture B-roll: a seeded gradient with a clear MOCK label and the prompt."""
    seed = hashlib.sha256(prompt.encode()).digest()
    c1, c2 = (seed[0], seed[1], seed[2]), (seed[3] // 2, seed[4] // 2, seed[5] // 2)
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(1, h - 1)
        d.line([(0, y), (w, y)], fill=tuple(int(c1[i] * (1 - t) + c2[i] * t) for i in range(3)))
    for i in range(6):  # a few soft shapes so motion is visible
        r = int(h * (0.08 + seed[6 + i] / 255 * 0.18))
        cx, cy = int(seed[12 + i] / 255 * w), int(seed[18 + i] / 255 * h)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 255, 255), width=max(2, h // 200))
    big, small = font(max(14, h // 12), True), font(max(9, h // 30))
    d.text((w / 2, h * 0.30), "MOCK IMAGE (test fixture)", font=big, fill=(255, 255, 255), anchor="ma",
           stroke_width=max(1, h // 300), stroke_fill=(0, 0, 0))
    y = h * 0.48
    for line in _wrap(d, prompt, small, int(w * 0.82), 5):
        d.text((w / 2, y), line, font=small, fill=(255, 255, 255), anchor="ma", stroke_width=1, stroke_fill=(0, 0, 0))
        y += h / 20
    return _save(img, out)


def graphic_card(out: Path, w: int, h: int, *, headline: str, body: str, style) -> Path:
    """Text-forward B-roll card (key fact or phrase), in the channel's colours."""
    img = Image.new("RGB", (w, h), hex_rgb(style.background_color))
    d = ImageDraw.Draw(img)
    accent = hex_rgb(style.accent_color)
    d.rectangle([int(w * 0.08), int(h * 0.30), int(w * 0.08) + max(6, w // 160), int(h * 0.70)], fill=accent)
    big, small = font(max(16, h // 9), True), font(max(10, h // 24))
    y = int(h * 0.30)
    for line in _wrap(d, headline, big, int(w * 0.78), 2):
        d.text((int(w * 0.11), y), line, font=big, fill=hex_rgb(style.primary_color))
        y += int(h / 8)
    y += h // 40
    for line in _wrap(d, body, small, int(w * 0.78), 3):
        d.text((int(w * 0.11), y), line, font=small, fill=(200, 205, 210))
        y += int(h / 18)
    return _save(img, out)


def overlay_png(out: Path, w: int, h: int, kind: str, text: str, sub: str, style) -> Path:
    """Transparent full-frame overlay for the FFmpeg graphics path (HyperFrames renders animated versions)."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    accent = hex_rgb(style.accent_color, 255)
    if kind == "chapter":
        f = font(max(16, h // 14), True)
        tw = d.textlength(text, font=f)
        pad = h // 40
        x0, y0 = int(w * 0.06), int(h * 0.08)
        d.rectangle([x0, y0, x0 + int(tw) + 2 * pad, y0 + int(h / 9)], fill=(0, 0, 0, 170))
        d.rectangle([x0, y0, x0 + max(6, w // 200), y0 + int(h / 9)], fill=accent)
        d.text((x0 + pad + max(6, w // 200), y0 + h // 60), text, font=f, fill=(255, 255, 255, 255))
    elif kind == "lower_third":
        f1, f2 = font(max(14, h // 20), True), font(max(10, h // 34))
        x0, y0 = int(w * 0.06), int(h * 0.74)
        width = int(max(d.textlength(text, font=f1), d.textlength(sub, font=f2))) + h // 20
        d.rectangle([x0, y0, x0 + width, y0 + int(h * 0.13)], fill=(0, 0, 0, 180))
        d.rectangle([x0, y0, x0 + max(6, w // 200), y0 + int(h * 0.13)], fill=accent)
        d.text((x0 + h // 36, y0 + h // 70), text, font=f1, fill=(255, 255, 255, 255))
        if sub:
            d.text((x0 + h // 36, y0 + int(h * 0.075)), sub, font=f2, fill=(220, 220, 220, 255))
    elif kind == "keyword":
        f = font(max(16, h // 12), True)
        tw = d.textlength(text, font=f)
        x0, y0 = int((w - tw) / 2) - h // 30, int(h * 0.38)
        d.rounded_rectangle([x0, y0, x0 + int(tw) + h // 15, y0 + int(h / 7)], radius=h // 50, fill=accent)
        d.text((w / 2, y0 + h // 60), text, font=f, fill=(20, 20, 20, 255), anchor="ma")
    return _save(img, out)


def wrap_plain(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width)
