"""Graphics stage: animated overlays (chapter cards, lower thirds, keyword callouts).

The HyperFrames composition (graphics/hyperframes/index.html) is always written so it can be edited or
previewed (`npx hyperframes preview` in that folder). Rendering:
  hyperframes : `hyperframes render --format webm` -> transparent graphics/overlay.webm, composited by FFmpeg
  ffmpeg      : the same overlays as transparent PNGs, faded in/out per scene by FFmpeg
  auto        : hyperframes when its CLI is installed locally, otherwise ffmpeg (recorded in the report)
The HyperFrames CLI is never downloaded automatically. Install once with
  npm.cmd install --prefix tools hyperframes@0.9.104      (inside video-factory-app)
or set HYPERFRAMES_BIN to an existing executable.
"""
from __future__ import annotations

import html
import os
import shutil
import subprocess
from pathlib import Path

from . import config
from . import graphics_draw as gd
from .util import atomic_write_json, atomic_write_text, sha256_file

HYPERFRAMES_VERSION = "0.9.104"  # npm "latest" checked 2026-11-28; Node >= 22 required


def find_hyperframes() -> str | None:
    env = os.environ.get("HYPERFRAMES_BIN")
    if env and Path(env).exists():
        return env
    for name in ("hyperframes.cmd", "hyperframes"):
        p = config.APP_ROOT / "tools" / "node_modules" / ".bin" / name
        if p.exists():
            return str(p)
    return shutil.which("hyperframes")


def overlay_items(manifest: dict) -> list[dict]:
    items = []
    for s in manifest["scenes"]:
        for k, o in enumerate(s.get("overlays", [])):
            items.append({"id": f"{s['id']}_{k}", "scene": s["id"], "type": o["type"], "text": o["text"],
                          "sub": o.get("sub", ""), "at": round(s["start"] + o["at"], 3),
                          "duration": o["duration"], "scene_at": o["at"]})
    return items


def composition_html(items: list[dict], w: int, h: int, fps: int, total: float, style) -> str:
    k = h / 1080
    acc = style.accent_color
    css = f"""html,body{{margin:0;padding:0;background:transparent;}}
#stage{{position:relative;width:{w}px;height:{h}px;overflow:hidden;font-family:{style.font},Arial,sans-serif;}}
.chapter{{position:absolute;left:6%;top:8%;padding:{18*k:.0f}px {34*k:.0f}px;background:rgba(0,0,0,.66);
  border-left:{10*k:.0f}px solid {acc};color:#fff;font-weight:700;font-size:{72*k:.0f}px;}}
.lower_third{{position:absolute;left:6%;top:74%;padding:{14*k:.0f}px {30*k:.0f}px;background:rgba(0,0,0,.7);
  border-left:{10*k:.0f}px solid {acc};color:#fff;}}
.lower_third .t{{font-size:{52*k:.0f}px;font-weight:700;display:block}}
.lower_third .s{{font-size:{32*k:.0f}px;color:#ddd;display:block}}
.keyword{{position:absolute;left:50%;top:38%;transform:translateX(-50%);padding:{12*k:.0f}px {40*k:.0f}px;
  background:{acc};color:#141414;font-weight:800;font-size:{86*k:.0f}px;border-radius:{18*k:.0f}px;white-space:nowrap;}}
"""
    divs, anim = [], []
    for n, it in enumerate(items, start=1):
        cls, eid = it["type"], f"ov{n}"
        inner = html.escape(it["text"])
        if cls == "lower_third":
            inner = f'<span class="t">{inner}</span><span class="s">{html.escape(it["sub"])}</span>'
        divs.append(f'  <div id="{eid}" class="clip {cls}" data-start="{it["at"]}" data-duration="{it["duration"]}" '
                    f'data-track-index="{n}">{inner}</div>')
        frm = {"chapter": "{opacity:0,x:-80,duration:0.5}", "lower_third": "{opacity:0,x:-60,duration:0.5}",
               "keyword": "{opacity:0,scale:0.6,duration:0.4}"}[cls]
        anim.append(f'    tl.from("#{eid}", {frm}, {it["at"]});')
        anim.append(f'    tl.to("#{eid}", {{opacity:0,duration:0.35}}, {round(it["at"] + it["duration"] - 0.35, 3)});')
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>overlay</title><style>
{css}</style></head>
<body>
<div id="stage" data-composition-id="overlay" data-start="0" data-width="{w}" data-height="{h}" data-fps="{fps}">
  <div class="clip" data-start="0" data-duration="{round(total, 3)}" data-track-index="0"></div>
{chr(10).join(divs)}
  <script src="https://cdn.jsdelivr.net/npm/gsap@3/dist/gsap.min.js"></script>
  <script>
    const tl = gsap.timeline({{ paused: true }});
{chr(10).join(anim)}
    window.__timelines = window.__timelines || {{}};
    window.__timelines.overlay = tl;
  </script>
</div>
</body></html>
"""


def run(job) -> dict:
    prof, d = job.profile, job.dir
    m = job.read("timeline/manifest.json")
    w, h, fps = prof.render.width, prof.render.height, prof.render.fps
    total = m["stats"]["frames"] / fps
    items = overlay_items(m)
    hf_dir = d / "graphics" / "hyperframes"
    atomic_write_text(hf_dir / "index.html", composition_html(items, w, h, fps, total, prof.style))
    engine = prof.render.graphics_engine
    binary = find_hyperframes()
    if engine == "hyperframes" and not binary:
        raise RuntimeError("graphics_engine is 'hyperframes' but the CLI is not installed. Run in video-factory-app: "
                           f"npm.cmd install --prefix tools hyperframes@{HYPERFRAMES_VERSION}")
    use_hf = bool(items) and (engine == "hyperframes" or (engine == "auto" and binary))
    out: dict = {"engine": "hyperframes" if use_hf else "ffmpeg", "items": items, "overlay": None, "pngs": {}}
    if use_hf:
        webm = d / "graphics" / "overlay.webm"
        tmp = webm.with_name("overlay.part.webm")
        r = subprocess.run([binary, "render", "--format", "webm", "--output", str(tmp), "--fps", str(fps),
                            "--quality", "standard"], cwd=hf_dir, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0 or not tmp.exists():
            if engine == "hyperframes":
                raise RuntimeError(f"HyperFrames render failed: {(r.stderr or r.stdout)[-1200:]}")
            job.log(f"HyperFrames render failed, using FFmpeg overlays: {(r.stderr or r.stdout)[-300:]}", level="WARN")
            out["engine"] = "ffmpeg"
        else:
            os.replace(tmp, webm)
            out["overlay"] = "graphics/overlay.webm"
            out["overlay_sha256"] = sha256_file(webm)
    if out["engine"] == "ffmpeg":
        for it in items:
            png = d / "graphics" / "overlays" / f"{it['id']}.png"
            gd.overlay_png(png, w, h, it["type"], it["text"], it["sub"], prof.style)
            out["pngs"][it["id"]] = {"path": png.relative_to(d).as_posix(), "sha256": sha256_file(png)}
    atomic_write_json(d / "graphics" / "graphics.json", out)
    return {"engine": out["engine"], "overlays": len(items), "hyperframes_cli": bool(binary)}
