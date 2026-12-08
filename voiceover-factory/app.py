"""Streamlit dashboard. Run with:  streamlit run app.py

The dashboard never reads or shows API keys. Batches run in a separate `python -m vf run` process so
they survive page reloads; pause/stop/resume go through the shared SQLite database.
"""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

from vf import db as dbm
from vf.batch import runner_active
from vf.config import FREE_MODEL, MAX_CONCURRENCY, Settings, redact
from vf.heygen import HeyGenClient, HeyGenError
from vf.importer import import_scripts, import_topics, parse_topics
from vf.models import ChannelConfig, LLMSettings, ReferenceScript, ResearchSettings
from vf.pipeline import BatchAbort, Ctx, ItemFailed, speak
from vf.util import fmt_duration

st.set_page_config(page_title="Voiceover Factory", layout="wide")

S = Settings.load()
DB = dbm.DB(S.db_path)


def ctx() -> Ctx:
    return Ctx(S, DB, echo=False)


def decode(upload) -> str:
    return upload.getvalue().decode("utf-8-sig", errors="replace")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("Voiceover Factory")
    left = S.time_left()
    if left.total_seconds() > 0:
        d, rem = divmod(int(left.total_seconds()), 86400)
        h, rem = divmod(rem, 3600)
        st.metric("Free promotion ends in", f"{d}d {h}h {rem // 60}m")
        st.caption(f"Deadline used: {S.deadline.isoformat()} (HeyGen gives no time zone; this is the "
                   "earliest possible end). Change with VF_PROMO_DEADLINE.")
    else:
        st.error("Promotion deadline has passed. Audio generation is disabled.")
    st.caption(f"Model locked to `{FREE_MODEL}`. Paid models are blocked in code.")
    st.caption("HEYGEN_API_KEY: " + ("set" if S.heygen_api_key else "MISSING (add to .env)"))
    page = st.radio("Page", ["Overview", "Channels", "Topics & scripts", "Run", "Voiceovers", "Logs"])

channels = DB.list_channels()
channel_ids = [c.id for c in channels]


def pick_channel(label="Channel", key="pick") -> str | None:
    if not channel_ids:
        st.info("Create a channel first (Channels page).")
        return None
    return st.selectbox(label, channel_ids, key=key,
                        format_func=lambda i: f"{i} ({next(c.name for c in channels if c.id == i)})")


# ------------------------------------------------------------------ overview
if page == "Overview":
    st.header("Overview")
    counts = DB.counts()
    cols = st.columns(5)
    for col, (label, key) in zip(cols, [("Done", dbm.DONE), ("Queued", dbm.QUEUED), ("Script ready", dbm.SCRIPT_READY),
                                        ("Failed", dbm.FAILED), ("Needs review", dbm.NEEDS_REVIEW)]):
        col.metric(label, counts.get(key, 0))
    st.metric("Total narration generated", fmt_duration(DB.total_narration_seconds()))
    rows = [{"id": v["id"], "channel": v["channel_id"], "status": v["status"], "topic": v["topic"],
             "seconds": round(v["duration_s"] or 0), "words": v["script_words"], "note": v["error"] or v["note"]}
            for v in DB.list_videos()]
    st.dataframe(rows, width="stretch", hide_index=True)

# ------------------------------------------------------------------ channels
elif page == "Channels":
    st.header("Channels")
    options = ["+ New channel"] + channel_ids
    sel = st.selectbox("Edit", options)
    cfg = ChannelConfig.model_construct(id="", name="") if sel == options[0] else DB.get_channel(sel)
    k = sel.replace(" ", "_")

    def load_instructions(key=k):
        up = st.session_state.get(f"instr_up_{key}")
        if up:
            st.session_state[f"instr_{key}"] = decode(up)

    c1, c2 = st.columns(2)
    cid = c1.text_input("Channel ID (a-z, 0-9, - _)", cfg.id, key=f"id_{k}", disabled=sel != options[0])
    name = c2.text_input("Channel name", cfg.name, key=f"name_{k}")
    st.file_uploader("Upload master script instructions (TXT or Markdown)", type=["txt", "md"],
                     key=f"instr_up_{k}", on_change=load_instructions)
    instructions = st.text_area("Master script instructions (used verbatim)", cfg.instructions, height=260,
                                key=f"instr_{k}")
    refs = st.file_uploader("Reference scripts (TXT or Markdown, optional; replaces current set)",
                            type=["txt", "md"], accept_multiple_files=True, key=f"refs_{k}")
    if cfg.reference_scripts:
        st.caption("Current references: " + ", ".join(r.name for r in cfg.reference_scripts))
    c1, c2, c3, c4 = st.columns(4)
    audience = c1.text_input("Target audience", cfg.audience, key=f"aud_{k}")
    language = c2.text_input("Language code (e.g. en)", cfg.language, key=f"lang_{k}")
    minutes = c3.number_input("Video length (minutes)", 0.5, 240.0, float(cfg.video_minutes), key=f"min_{k}")
    wpm = c4.number_input("Words per minute", 60, 260, cfg.words_per_minute, key=f"wpm_{k}")

    st.subheader("Voice")

    def use_voice(key=k):
        st.session_state[f"voice_{key}"] = st.session_state[f"vsel_{key}"]

    voice = st.text_input("HeyGen voice ID (public or instant voice)", cfg.voice_id, key=f"voice_{k}")
    if st.button("Load public voices for this language", key=f"loadv_{k}"):
        if not S.heygen_api_key:
            st.error("HEYGEN_API_KEY is not set")
        else:
            try:
                res = HeyGenClient(S.heygen_api_key, S.heygen_base_url).list_voices(
                    public=True, language=language.strip().lower() or None, limit=50)
                st.session_state[f"voices_{k}"] = res.get("data", [])
            except HeyGenError as e:
                st.error(redact(e))
    vs = st.session_state.get(f"voices_{k}", [])
    if vs:
        st.selectbox("Public voices", [v["voice_id"] for v in vs], key=f"vsel_{k}",
                     format_func=lambda i: next(f"{v.get('name')} · {v.get('gender') or '-'} · "
                                                f"{', '.join(v.get('tags') or [])}" for v in vs if v["voice_id"] == i))
        st.button("Use this voice", on_click=use_voice, key=f"usev_{k}")

    st.subheader("Script generation and research")
    c1, c2, c3 = st.columns(3)
    prov = c1.selectbox("LLM provider", ["manual", "openai_compatible", "kiro_cli"],
                        ["manual", "openai_compatible", "kiro_cli"].index(cfg.llm.provider), key=f"prov_{k}",
                        help="manual = import finished scripts. kiro_cli needs KIRO_API_KEY in .env.")
    model = c2.text_input("LLM model", cfg.llm.model, key=f"model_{k}")
    base = c3.text_input("Base URL (OpenAI-compatible)", cfg.llm.base_url, key=f"base_{k}")
    keyenv = st.text_input("Environment variable holding the LLM key", cfg.llm.api_key_env, key=f"kenv_{k}")
    c1, c2 = st.columns(2)
    rmode = c1.selectbox("Research mode", ["none", "notes", "search"],
                         ["none", "notes", "search"].index(cfg.research.mode), key=f"rm_{k}",
                         help="search needs BRAVE_API_KEY in .env")
    rmax = c2.number_input("Max sources", 1, 15, cfg.research.max_sources, key=f"rmax_{k}")
    rnotes = st.text_area("Research notes (used when mode = notes)", cfg.research.notes, key=f"rn_{k}")
    outdir = st.text_input("Output directory (blank = ./output/<channel id>)", cfg.output_dir, key=f"out_{k}")

    if st.button("Save channel", type="primary", key=f"save_{k}"):
        try:
            new_refs = ([ReferenceScript(name=u.name, text=decode(u)) for u in refs]
                        if refs else cfg.reference_scripts)
            new = ChannelConfig(
                id=cfg.id or cid, name=name or cid, instructions=instructions, reference_scripts=new_refs,
                audience=audience, language=language, video_minutes=minutes, words_per_minute=int(wpm),
                voice_id=voice.strip(), output_dir=outdir.strip(),
                research=ResearchSettings(mode=rmode, max_sources=int(rmax), notes=rnotes,
                                          query_template=cfg.research.query_template),
                llm=LLMSettings(provider=prov, model=model, base_url=base, api_key_env=keyenv,
                                temperature=cfg.llm.temperature, kiro_args=cfg.llm.kiro_args),
                expressiveness_boost=cfg.expressiveness_boost, speed=cfg.speed,
                consistent_seed=cfg.consistent_seed, strip_bracketed=cfg.strip_bracketed, max_chars=cfg.max_chars)
            DB.save_channel(new)
            st.success(f"Saved '{new.id}'")
        except Exception as e:  # noqa: BLE001
            st.error(str(e))

    if sel != options[0]:
        st.subheader("Test audio")
        st.caption("Sends one short request on the free model with this channel's saved voice.")
        test_text = st.text_input("Test sentence", "This is a short test of the channel voice.", key=f"tt_{k}")
        if st.button("Generate test audio", key=f"test_{k}"):
            if not cfg.voice_id:
                st.error("Save a voice ID first")
            else:
                out = S.data_dir / "tests" / datetime.now().strftime("%Y%m%d-%H%M%S")
                try:
                    with st.spinner("Generating..."):
                        speak(ctx(), text=test_text, voice_id=cfg.voice_id, language=cfg.language, out_dir=out)
                    st.audio((out / "voiceover.mp3").read_bytes(), format="audio/mp3")
                except (BatchAbort, ItemFailed) as e:
                    st.error(redact(e))
        if st.button("Delete channel (keeps files on disk)", key=f"del_{k}"):
            DB.delete_channel(sel)
            st.rerun()

# ------------------------------------------------------------------ topics & scripts
elif page == "Topics & scripts":
    st.header("Topics and scripts")
    cid = pick_channel()
    if cid:
        st.subheader("Import topic list")
        up = st.file_uploader("TXT or Markdown, one topic per line", type=["txt", "md"], key="topics_up")
        pasted = st.text_area("...or paste topics", height=120)
        c1, c2 = st.columns(2)
        force = c1.checkbox("Import even if it looks like a duplicate")
        allch = c2.checkbox("Check duplicates across all channels")
        if st.button("Import topics"):
            text = decode(up) if up else pasted
            res = import_topics(ctx(), cid, parse_topics(text), force=force, all_channels=allch)
            st.success(f"Added {len(res['added'])}; skipped {len(res['skipped'])} duplicate(s)")
            for sk in res["skipped"]:
                st.write(f"Duplicate: {sk['topic']} (similar to video {sk['duplicate_of']}, {sk['similarity']:.0%})")

        st.subheader("Import finished scripts (skips script generation)")
        ups = st.file_uploader("TXT or Markdown files", type=["txt", "md"], accept_multiple_files=True, key="scripts_up")
        if st.button("Import scripts") and ups:
            tmp = S.data_dir / "uploads"
            tmp.mkdir(parents=True, exist_ok=True)
            paths = []
            for u in ups:
                p = tmp / Path(u.name).name
                p.write_bytes(u.getvalue())
                paths.append(p)
            for r in import_scripts(ctx(), cid, paths):
                st.write(r)

        held = DB.list_videos(cid, dbm.NEEDS_REVIEW)
        if held:
            st.subheader("Scripts held for duplicate review")
            for v in held:
                a, b = st.columns([4, 1])
                a.write(f"#{v['id']} {v['topic']}: {v['note']}")
                if b.button("Approve", key=f"ap{v['id']}"):
                    DB.set_video(v["id"], status=dbm.SCRIPT_READY)
                    st.rerun()

# ------------------------------------------------------------------ run
elif page == "Run":
    st.header("Run batch")
    active = runner_active(DB)
    paused = DB.get_control("paused") == "1"
    if S.time_left().total_seconds() <= 0:
        st.error("Deadline passed: audio generation is disabled.")
    c1, c2, c3, c4 = st.columns(4)
    conc = c1.number_input("Concurrency", 1, MAX_CONCURRENCY, 1,
                           help="Start at 1. HeyGen documents 30 requests/min per member; this app also "
                                f"caps concurrency at {MAX_CONCURRENCY}.")
    rpm = c2.number_input("Requests per minute", 1, 30, S.rpm)
    mode = c3.selectbox("Stages", ["Scripts + audio", "Scripts only", "Audio only"])
    chs = c4.multiselect("Channels (blank = all)", channel_ids)
    retry = st.checkbox("Re-queue failed videos first")
    lim = st.number_input("Limit number of videos (0 = no limit)", 0, 10_000, 0)

    if st.button("Start batch", type="primary", disabled=active):
        cmd = [sys.executable, "-m", "vf", "run", "--concurrency", str(int(conc)), "--rpm", str(int(rpm))]
        if mode == "Scripts only":
            cmd.append("--script-only")
        if mode == "Audio only":
            cmd.append("--voice-only")
        for c in chs:
            cmd += ["--channel", c]
        if retry:
            cmd.append("--retry-failed")
        if lim:
            cmd += ["--limit", str(int(lim))]
        S.log_dir.mkdir(parents=True, exist_ok=True)
        with open(S.log_dir / "runner.out", "a") as fh:
            subprocess.Popen(cmd, cwd=S.root, stdout=fh, stderr=subprocess.STDOUT)
        st.success("Batch started. It resumes unfinished work automatically.")
    b1, b2, b3 = st.columns(3)
    if b1.button("Pause", disabled=not active or paused):
        DB.set_control("paused", "1")
        st.rerun()
    if b2.button("Resume", disabled=not paused):
        DB.set_control("paused", "0")
        st.rerun()
    if b3.button("Stop after current segment", disabled=not active):
        DB.set_control("stop", "1")
    fatal = DB.get_control("fatal_error")
    if fatal:
        st.error(f"Last batch stopped on a fatal error: {fatal}")

    @st.fragment(run_every=3)
    def live():
        st.write("Runner:", "paused" if DB.get_control("paused") == "1" and runner_active(DB)
                 else "running" if runner_active(DB) else "idle")
        st.write(DB.counts())
        st.write(f"Narration so far: {fmt_duration(DB.total_narration_seconds())}")
        st.code("\n".join(f"{r['ts'][11:19]} {r['level']:<5} {r['message']}" for r in DB.get_logs(limit=15)) or "no logs yet")

    live()

# ------------------------------------------------------------------ voiceovers
elif page == "Voiceovers":
    st.header("Completed voiceovers")
    cid = st.selectbox("Channel", ["(all)"] + channel_ids)
    for v in DB.list_videos(None if cid == "(all)" else cid, dbm.DONE):
        out = Path(v["out_dir"])
        with st.expander(f"#{v['id']} [{v['channel_id']}] {v['topic']} · {fmt_duration(v['duration_s'] or 0)}"):
            mp3, wav = out / "voiceover.mp3", out / "voiceover.wav"
            if mp3.exists():
                st.audio(mp3.read_bytes(), format="audio/mp3")
                st.download_button("Download MP3", mp3.read_bytes(), f"{out.name}.mp3", "audio/mpeg", key=f"m{v['id']}")
            if wav.exists():
                st.download_button("Download WAV", wav.read_bytes(), f"{out.name}.wav", "audio/wav", key=f"w{v['id']}")
            st.caption(str(out))

# ------------------------------------------------------------------ logs
else:
    st.header("Logs")

    @st.fragment(run_every=3)
    def logs():
        vid = st.session_state.get("log_video")
        rows = DB.get_logs(vid, 300)
        st.code("\n".join(f"{r['ts'][:19]} {r['level']:<5} {('#' + str(r['video_id'])) if r['video_id'] else '':<5} "
                          f"{r['message']}" for r in rows) or "no logs yet")

    st.number_input("Filter by video ID (0 = all)", 0, 100000, 0, key="log_video_n")
    st.session_state["log_video"] = st.session_state["log_video_n"] or None
    logs()
