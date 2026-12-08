"""Render stage: per-scene clips (cached), stream-copy concat, audio mix with loudness normalisation,
one final pass for the HyperFrames overlay and burned-in captions, then technical QC.

Replacing one scene's asset re-encodes only that scene's clip; the concat and the final pass are repeated.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from . import config
from .broll import image_motion
from .media import MediaError, ffmpeg, loudness, loudnorm_measure, probe
from .util import atomic_write_json, read_json, sha256_file, sha256_json

RENDER_VERSION = 1
FADE = 0.35


def _even(x: float) -> int:
    return int(round(x / 2)) * 2


def _scene_spec(job, s: dict, gfx: dict, track=()) -> dict:
    prof = job.profile
    a = s["asset"]
    motion = image_motion(s, prof.style.ken_burns) if a["kind"] == "image" and a["status"] != "placeholder" else None
    background = []
    if a["kind"] != "video" and not a["path"].startswith("replacements/"):
        for slot in track:
            start = max(slot["start_frame"], s["start_frame"])
            end = min(slot["end_frame"], s["end_frame"])
            if start < end:
                background.append({"path": slot["path"], "sha256": slot["sha256"], "frames": end - start,
                                   "offset": start - slot["start_frame"],
                                   "slot_frames": slot["end_frame"] - slot["start_frame"],
                                   "motion": image_motion(slot, prof.style.ken_burns and slot["filled"])})
    overlays = []
    if gfx["engine"] == "ffmpeg":
        for k, o in enumerate(s.get("overlays", [])):
            png = gfx["pngs"].get(f"{s['id']}_{k}")
            if png:
                overlays.append({"png": png["path"], "sha256": png["sha256"], "at": o["at"], "duration": o["duration"]})
    r = prof.render
    return {"v": RENDER_VERSION, "asset": a["sha256"], "kind": a["kind"], "frames": s["frames"], "w": r.width,
            "h": r.height, "fps": r.fps, "crf": r.crf, "preset": r.preset,
            "motion": motion or False, "zoom_in": s["index"] % 2 == 0, "overlays": overlays,
            **({"background": background} if background else {})}


def _render_scene(job, s: dict, spec: dict, out: Path) -> None:
    d = job.dir
    w, h, fps, frames = spec["w"], spec["h"], spec["fps"], spec["frames"]
    dur = frames / fps
    src = str(d / s["asset"]["path"])
    background = spec.get("background", [])
    if background:
        args, graph = [], []
        for i, part in enumerate(background):
            args += ["-i", str(d / part["path"])]
            (z0, x0), (z1, x1) = part["motion"] or ((1, 0.5), (1, 0.5))
            phase = f"(on+{part['offset']})/{max(1, part['slot_frames'] - 1)}"
            z = f"{z0}+({z1-z0:.8f})*{phase}"
            x = f"{x0}+({x1-x0:.8f})*{phase}"
            label = f"bg{i}" if len(background) > 1 else "b0"
            w2, h2 = (_even(w * 1.25), _even(h * 1.25)) if part["motion"] else (w, h)
            graph.append(f"[{i}:v]scale={w2}:{h2}:force_original_aspect_ratio=increase,crop={w2}:{h2},"
                         f"zoompan=z='{z}':x='(iw-iw/zoom)*({x})':y='(ih-ih/zoom)/2':"
                         f"d={part['frames']}:s={w}x{h}:fps={fps},setsar=1[{label}]")
        if len(background) > 1:
            graph.append("".join(f"[bg{i}]" for i in range(len(background))) +
                         f"concat=n={len(background)}:v=1:a=0[b0]")
    elif spec["kind"] == "video":
        args = ["-stream_loop", "-1", "-i", src]
        graph = [f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},setsar=1[b0]"]
    elif spec["motion"]:
        w2, h2 = _even(w * 1.25), _even(h * 1.25)
        (z0, x0), (z1, x1) = spec["motion"]
        last_frame = max(1, frames - 1)
        z = f"{z0}+({z1-z0:.8f})*on/{last_frame}"
        focus = f"{x0}+({x1-x0:.8f})*on/{last_frame}"
        args = ["-i", src]
        graph = [f"[0:v]scale={w2}:{h2}:force_original_aspect_ratio=increase,crop={w2}:{h2},"
                 f"zoompan=z='{z}':x='(iw-iw/zoom)*({focus})':y='(ih-ih/zoom)/2':d={frames}:s={w}x{h}:fps={fps},setsar=1[b0]"]
    else:
        args = ["-loop", "1", "-framerate", str(fps), "-i", src]
        graph = [f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1[b0]"]
    cur = "b0"
    for n, o in enumerate(spec["overlays"], start=1):
        a0, a1 = o["at"], min(dur, o["at"] + o["duration"])
        args += ["-loop", "1", "-framerate", str(fps), "-t", f"{dur:.4f}", "-i", str(d / o["png"])]
        input_index = n + max(0, len(background) - 1)
        graph.append(f"[{input_index}:v]format=rgba,fade=t=in:st={a0:.3f}:d={FADE}:alpha=1,"
                     f"fade=t=out:st={max(a0, a1 - FADE):.3f}:d={FADE}:alpha=1[o{n}]")
        graph.append(f"[{cur}][o{n}]overlay=0:0:enable='between(t,{a0:.3f},{a1:.3f})'[b{n}]")
        cur = f"b{n}"
    graph.append(f"[{cur}]format=yuv420p[vout]")
    ffmpeg([*args, "-filter_complex", ";".join(graph), "-map", "[vout]", "-frames:v", str(frames), "-r", str(fps),
            "-c:v", "libx264", "-preset", spec["preset"], "-crf", str(spec["crf"]), "-pix_fmt", "yuv420p",
            "-profile:v", "high", "-g", str(fps * 2), "-video_track_timescale", str(fps * 512), "-an",
            "-f", "mp4", str(out)])


def _mix_audio(job, total: float) -> tuple[Path, dict]:
    prof, d = job.profile, job.dir
    a = prof.audio
    rd = d / "render"
    vo = d / "audio" / "voiceover.wav"
    music = None
    if a.music_path:
        music = Path(a.music_path)
        music = music if music.is_absolute() else config.APP_ROOT / music
        if not music.exists():
            raise RuntimeError(f"Music file not found: {music}")
    key = sha256_json({"vo": sha256_file(vo), "music": sha256_file(music) if music else None,
                       "a": a.model_dump(), "t": round(total, 4), "v": RENDER_VERSION})
    mix = rd / "mix.wav"
    info = read_json(rd / "mix.json", {}) or {}
    if mix.exists() and info.get("key") == key:
        return mix, info
    premix = rd / "premix.wav"
    st = "aresample=48000,aformat=channel_layouts=stereo"
    if music:
        if a.duck:
            fc = (f"[0:a]{st},asplit=2[n][sc];[1:a]{st},volume={a.music_volume_db}dB[m0];"
                  "[m0][sc]sidechaincompress=threshold=0.02:ratio=12:attack=20:release=400[m];"
                  "[n][m]amix=inputs=2:duration=first:normalize=0[a]")
        else:
            fc = f"[0:a]{st}[n];[1:a]{st},volume={a.music_volume_db}dB[m];[n][m]amix=inputs=2:duration=first:normalize=0[a]"
        ffmpeg(["-i", str(vo), "-stream_loop", "-1", "-i", str(music), "-filter_complex", fc, "-map", "[a]",
                "-t", f"{total:.4f}", "-c:a", "pcm_s16le", str(premix)])
    else:
        ffmpeg(["-i", str(vo), "-af", st, "-t", f"{total:.4f}", "-c:a", "pcm_s16le", str(premix)])
    m = loudnorm_measure(premix, a.loudness_lufs, a.true_peak_db)
    tmp = rd / "mix.part.wav"
    if m.get("input_i") in (None, "-inf") or float(m["input_i"]) < -70:
        shutil.copyfile(premix, tmp)
    else:
        ln = (f"loudnorm=I={a.loudness_lufs}:TP={a.true_peak_db}:LRA=11:measured_I={m['input_i']}:"
              f"measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
              f"offset={m['target_offset']}:linear=true,aresample=48000")
        ffmpeg(["-i", str(premix), "-af", ln, "-c:a", "pcm_s16le", str(tmp)])
    os.replace(tmp, mix)
    premix.unlink(missing_ok=True)
    info = {"key": key, "music": str(music) if music else None, "music_license": a.music_license or None,
            "ducking": bool(music and a.duck), "loudnorm_input": {k: m.get(k) for k in ("input_i", "input_tp", "input_lra")}}
    atomic_write_json(rd / "mix.json", info)
    return mix, info


def run(job) -> dict:
    prof, d = job.profile, job.dir
    r = prof.render
    m = job.read("timeline/manifest.json")
    gfx = job.read("graphics/graphics.json")
    rd = d / "render"
    (rd / "scenes").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    rendered = reused = 0
    names = []
    for s in m["scenes"]:
        spec = _scene_spec(job, s, gfx, m.get("image_track", []))
        key = sha256_json(spec)[:12]
        out = rd / "scenes" / f"{s['id']}-{key}.mp4"
        if out.exists():
            reused += 1
        else:
            for stale in (rd / "scenes").glob(f"{s['id']}-*.mp4"):
                stale.unlink()
            tmp = rd / "scenes" / f"{s['id']}-{key}.part.mp4"
            _render_scene(job, s, spec, tmp)
            os.replace(tmp, out)
            rendered += 1
            if rendered % 10 == 0:
                job.log(f"Rendered {rendered} scene clips ({reused} reused) of {len(m['scenes'])}")
        names.append(out.name)
    (rd / "concat.txt").write_text("".join(f"file 'scenes/{n}'\n" for n in names), encoding="utf-8")
    ffmpeg(["-f", "concat", "-safe", "0", "-i", "concat.txt", "-c", "copy", "-f", "mp4", "video.part.mp4"], cwd=rd)
    os.replace(rd / "video.part.mp4", rd / "video.mp4")
    total = m["stats"]["frames"] / r.fps
    mix, mix_info = _mix_audio(job, total)
    # final pass
    inputs, graph, cur = ["-i", "video.mp4"], [], "[0:v]"
    if gfx["engine"] == "hyperframes" and gfx.get("overlay"):
        inputs += ["-c:v", "libvpx-vp9", "-i", str(d / gfx["overlay"])]
        graph.append(f"{cur}[1:v]overlay=0:0:eof_action=pass[v1]")
        cur = "[v1]"
    cap = prof.style.captions
    if cap.enabled and cap.burn_in and (d / "graphics" / "captions.ass").exists():
        shutil.copyfile(d / "graphics" / "captions.ass", rd / "captions.ass")
        graph.append(f"{cur}subtitles=captions.ass[v2]")
        cur = "[v2]"
    a_idx = inputs.count("-i")
    inputs += ["-i", str(mix)]
    final = d / "exports" / f"{job.project['id']}.mp4"
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(final.stem + ".part.mp4")
    if graph:
        graph.append(f"{cur}format=yuv420p[vout]")
        venc = ["-filter_complex", ";".join(graph), "-map", "[vout]", "-c:v", "libx264", "-preset", r.preset,
                "-crf", str(r.crf), "-pix_fmt", "yuv420p", "-profile:v", "high", "-r", str(r.fps)]
    else:
        venc = ["-map", "0:v", "-c:v", "copy"]
    ffmpeg([*inputs, *venc, "-map", f"{a_idx}:a", "-c:a", "aac", "-b:a", r.audio_bitrate, "-ar", "48000",
            "-t", f"{total:.4f}", "-movflags", "+faststart", "-f", "mp4", str(tmp)], cwd=rd)
    os.replace(tmp, final)
    qc = quality_checks(job, final, m)
    atomic_write_json(rd / "qc.json", qc)
    failed = [c["name"] for c in qc["checks"] if not c["pass"]]
    if failed:
        job.log(f"QC checks not passed: {', '.join(failed)}", level="WARN")
    return {"final": final.relative_to(d).as_posix(), "scenes_rendered": rendered, "scenes_reused": reused,
            "render_s": round(time.monotonic() - t0, 1), "qc_failed": failed, "graphics_engine": gfx["engine"],
            "music": bool(mix_info.get("music"))}


def quality_checks(job, final: Path, m: dict) -> dict:
    prof = job.profile
    r, a = prof.render, prof.audio
    p = probe(final)
    try:
        lo = loudness(final)
    except MediaError:
        lo = {"integrated_lufs": None, "true_peak_dbtp": None}
    narration = m["stats"]["frames"] / r.fps
    track = m.get("image_track")
    placeholders = sum(not slot["filled"] for slot in track or ()) + sum(
        s["asset"]["status"] == "placeholder" and (not track or s["type"] == "talking_head") for s in m["scenes"])
    checks = [
        ("video_codec_h264", p.get("video_codec") == "h264", p.get("video_codec")),
        ("pixel_format_yuv420p", p.get("pix_fmt") == "yuv420p", p.get("pix_fmt")),
        ("resolution", (p.get("width"), p.get("height")) == (r.width, r.height), f"{p.get('width')}x{p.get('height')}"),
        ("frame_rate", p.get("fps") is not None and abs(p["fps"] - r.fps) < 0.01, p.get("fps")),
        ("has_audio_aac", p.get("audio_codec") == "aac", p.get("audio_codec")),
        ("duration_matches_narration", abs(p["duration_s"] - narration) <= 1 / r.fps + 0.06,
         f"{p['duration_s']:.3f}s vs {narration:.3f}s"),
        ("integrated_loudness", lo["integrated_lufs"] is not None and abs(lo["integrated_lufs"] - a.loudness_lufs) <= 1.0,
         lo["integrated_lufs"]),
        ("true_peak", lo["true_peak_dbtp"] is not None and lo["true_peak_dbtp"] <= a.true_peak_db + 0.1,
         lo["true_peak_dbtp"]),
        ("talking_head_ratio", bool(m["stats"]["ratio_ok"]), m["stats"]["talking_head_ratio"]),
    ]
    return {"checks": [{"name": n, "pass": bool(ok), "measured": v} for n, ok, v in checks],
            "placeholder_scenes": placeholders, "probe": p, "loudness": lo,
            "note": "Automated checks cover format, timing and loudness only. They do not verify facts, "
                    "lip sync or visual quality."}
