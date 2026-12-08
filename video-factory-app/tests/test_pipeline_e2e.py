"""End to end with mock providers at a tiny resolution: script -> voice -> timing -> plan -> assets ->
captions -> graphics -> render -> export, then a no-op re-run and a single-scene replacement.
Uses real FFmpeg. Everything is a labelled test fixture (no network, no cost)."""
import json
from pathlib import Path

from PIL import Image

from factory.cli import main
from factory.config import Settings
from factory.media import ffmpeg, probe
from factory.pipeline import run_project
from factory.profiles import ChannelProfile, load_profile, new_profile, save_profile
from factory.store import Store


def _setup(tmp_path):
    s = Settings.load(tmp_path / "data")
    st = Store(s.db_path)
    p = new_profile("mockch", "Mock Channel", llm="mock", tts="mock", image="mock", minutes=0.5, host_name="Test Host")
    p = p.model_copy(update={"render": p.render.model_copy(update={"width": 320, "height": 180, "preset": "ultrafast",
                                                                    "graphics_engine": "ffmpeg"})})
    p.script.instructions = "test"
    save_profile(s.channels_dir, ChannelProfile.model_validate(json.loads(p.model_dump_json())))
    return s, st


def test_full_pipeline_rerun_and_replacement(tmp_path):
    s, st = _setup(tmp_path)
    proj = st.add_project("mockch", "7 Things You Should Never Plug Into a Power Strip", s.projects_dir)
    res = run_project(s, st, proj["id"], echo=False)
    assert res["status"] == "done", st.get_project(proj["id"])["error"]
    d = Path(proj["dir"])
    final = d / "exports" / f"{proj['id']}.mp4"
    info = probe(final)
    assert (info["width"], info["height"], info["video_codec"], info["pix_fmt"]) == (320, 180, "h264", "yuv420p")
    report = json.loads((d / "exports" / "production_report.json").read_text(encoding="utf-8"))
    assert report["fixture_used"] is True and report["placeholders"].get("talking_head", 0) >= 1
    assert {c["name"] for c in report["qc"] if not c["pass"]} <= {"talking_head_ratio"}, report["qc"]
    for f in ("captions.srt", "chapters.txt", "avatar_jobs.json", "ai_video_jobs.json"):
        assert (d / "exports" / f).exists()
    assert (d / "graphics" / "hyperframes" / "index.html").read_text(encoding="utf-8").count('class="clip') >= 1
    assert json.loads((d / "exports" / "avatar_jobs.json").read_text(encoding="utf-8"))["jobs"][0]["audio_16k_wav"].endswith(".wav")

    # second run: nothing changed, nothing re-runs
    before = {p.name: p.stat().st_mtime_ns for p in (d / "render" / "scenes").glob("*.mp4")}
    assert run_project(s, st, proj["id"], echo=False)["status"] == "done"
    assert all(r["summary"] for r in st.stages(proj["id"]))
    assert {p.name: p.stat().st_mtime_ns for p in (d / "render" / "scenes").glob("*.mp4")} == before
    assert sum("up to date" in e["message"] for e in st.events(proj["id"], 20)) == 9

    # replace one placeholder: only that scene's clip is re-encoded
    m = json.loads((d / "timeline" / "manifest.json").read_text(encoding="utf-8"))
    target = next(sc for sc in m["scenes"] if sc["asset"]["status"] == "placeholder")
    img = tmp_path / "replacement.png"
    Image.new("RGB", (640, 360), (20, 120, 200)).save(img)
    assert main(["--data-dir", str(s.data_dir), "replace", "--project", proj["id"], "--scene", target["id"],
                 "--file", str(img)]) == 0
    assert run_project(s, st, proj["id"], echo=False)["status"] == "done"
    render = json.loads(st.stage(proj["id"], "render")["summary"])
    assert render["scenes_rendered"] == 1 and render["scenes_reused"] == len(m["scenes"]) - 1
    m2 = json.loads((d / "timeline" / "manifest.json").read_text(encoding="utf-8"))
    assert next(sc for sc in m2["scenes"] if sc["id"] == target["id"])["asset"]["status"] == "user"
    assert m2["version"] == m["version"] + 1

    # Dropping a numbered B-roll image invalidates assets and the export without regenerating narration.
    Image.new("RGB", (640, 360), (60, 95, 150)).save(d / "broll_images" / "01.png")
    assert run_project(s, st, proj["id"], echo=False)["status"] == "done"
    updated = json.loads((d / "timeline" / "manifest.json").read_text(encoding="utf-8"))
    track = updated["image_track"]
    assert len(track) == 25 and track[0]["path"] == "broll_images/01.png"
    assert track[0]["start_frame"] == 0 and track[-1]["end_frame"] == updated["scenes"][-1]["end_frame"]
    assert all(a["end_frame"] == b["start_frame"] for a, b in zip(track, track[1:]))


def test_batch_runs_queued_topics_and_tracks_costs(tmp_path):
    s, st = _setup(tmp_path)
    topics = tmp_path / "topics.txt"
    topics.write_text("Why extension cords overheat\nWhy extension cords overheat!\nHow surge protectors work\n")
    assert main(["--data-dir", str(s.data_dir), "topics", "--channel", "mockch", "--file", str(topics)]) == 0
    assert len(st.list_projects("mockch")) == 2  # the near-duplicate topic was skipped
    assert main(["--data-dir", str(s.data_dir), "run", "--channel", "mockch", "--until-stage", "assets"]) == 0
    assert {p["status"] for p in st.list_projects("mockch")} == {"partial"}
    costs = st.costs()
    assert costs and all(c["fixture"] for c in costs) and sum(c["usd"] for c in costs) == 0


def test_library_production_without_avatar_tools(tmp_path):
    settings, store = _setup(tmp_path)
    library = tmp_path / "footage"
    library.mkdir()
    clip = library / "blue.mp4"
    ffmpeg(["-f", "lavfi", "-i", "color=blue:s=320x180:r=30:d=20", "-c:v", "libx264", str(clip)])
    (library / "blue.txt").write_text("fabric sewing needle cotton", encoding="utf-8")
    profile = load_profile(settings.channels_dir, "mockch")
    profile.video_library = str(library)
    save_profile(settings.channels_dir, profile)
    script = tmp_path / "script.txt"
    line = "Cut the cotton fabric and thread the sewing needle. Then fold the cotton fabric and pin the edge."
    script.write_text("\n\n".join([line] * 8), encoding="utf-8")
    base = ["--data-dir", str(settings.data_dir), "produce"]
    assert main([*base, "--channel", "mockch", "--topic", "Sewing cotton", "--script", str(script)]) == 0
    project = store.list_projects()[0]
    folder = Path(project["dir"])
    manifest = json.loads((folder / "timeline/manifest.json").read_text(encoding="utf-8"))
    matches = [scene for scene in manifest["scenes"] if scene.get("library_matched")]
    assert matches and all(scene["asset"]["provider"] == "library" for scene in matches)
    assert not any(scene["type"] == "talking_head" for scene in manifest["scenes"])
    assert not probe(folder / matches[0]["asset"]["path"])["has_audio"]
    assert '<video ' in (folder / "index.html").read_text(encoding="utf-8")
    assert (folder / "index.html").read_text(encoding="utf-8").count('data-track-index="0"') == 25
    assert any(scene["asset"]["status"] == "placeholder" for scene in manifest["scenes"])
    assert main(["--data-dir", str(settings.data_dir), "capcut", "--project", project["id"]]) == 0
    bundle = folder / "exports/capcut"
    assert len(list((bundle / "01-image-clips").glob("*.mp4"))) == 25
    assert list((bundle / "02-overlay-clips").glob("*.mp4"))
    assert not probe(bundle / "Background reel.mp4")["has_audio"]
    assert probe(bundle / "Narration.wav")["has_audio"]
    assert abs(probe(bundle / "Background reel.mp4")["duration_s"] - manifest["stats"]["duration_s"]) < 0.10
    assert main([*base, "--project", project["id"], "--allow-placeholders"]) == 0
    assert probe(folder / "exports" / f"{project['id']}.mp4")["has_audio"]


def test_voice_queue_reuses_saved_audio_after_provider_change(tmp_path):
    settings, store = _setup(tmp_path)
    args = ["--data-dir", str(settings.data_dir), "voice-queue", "--channel", "mockch",
            "--topic", "Winter coats", "--topic", "Winter hats", "--topic", "Winter coats"]
    assert main(args) == 0
    projects = store.list_projects("mockch")
    assert len(projects) == 2
    project = projects[0]
    folder = Path(project["dir"])
    master = folder / "audio/voiceover.wav"
    before = master.stat().st_mtime_ns
    assert (folder / "inputs/saved_voice.json").is_file()
    assert not (folder / "timeline/manifest.json").exists()
    profile = load_profile(settings.channels_dir, "mockch")
    profile.script.voice_id = "fixture-voice-id"
    profile.providers.tts = "heygen"
    save_profile(settings.channels_dir, profile)
    assert run_project(settings, store, project["id"], until_stage="timing", echo=False)["status"] == "partial"
    assert master.stat().st_mtime_ns == before
