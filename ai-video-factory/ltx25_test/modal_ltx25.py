"""Modal side of the standalone LTX-2.5 avatar benchmark. Run it from the local CLI (python -m ltx25_test ...).

This module reuses, unchanged, the community template https://github.com/tenitsky/ltx-2.5-template-files at a
pinned commit: its long-form FLF2V workflow, its comfyui-ltx-longform custom nodes (audio split, original-audio mux,
frame trim, stitch) and the model files its setup.sh downloads. Only the RunPod plumbing is replaced:

  RunPod setup.sh                         here
  baked ComfyUI image (v0.35.0)           ComfyUI v0.35.0 cloned into the Modal image
  /workspace network volume               Modal volume `avatar-weights-ltx25` mounted at /vol
  model downloads on first pod boot       `download`: a CPU-only function (no GPU), official repos only
  ComfyUI server on port 8188, Jupyter    ComfyUI started inside one function call on 127.0.0.1, then stopped
  Workflow -> Export (API) in the browser `export_workflow`: the same frontend export, run headless on CPU

Not carried over from setup.sh: the Jupyter auth patch, FileBrowser, the DNS rewrite, the ungated mirror fallback
(lxxxy6/LTX-2.5, an unofficial re-upload of licence-gated weights), and `exec /start.sh`.
"""
from __future__ import annotations

import time
from pathlib import Path

import modal

T0 = time.time()  # inside a container this is the container start (module import)

TEMPLATE_REPO = "https://github.com/tenitsky/ltx-2.5-template-files.git"
TEMPLATE_COMMIT = "dc44b9cf2c57cc6c34a22e645bda054e61982e75"  # main, 2026-10-24
TEMPLATE_DIR = "/opt/ltx25-template"
WORKFLOW_FILE = "workflows/ltx2-5_long_video_workflow.json"
COMFY_TAG = "v0.35.0"  # the version the template was validated on (runpod/comfyui:...-comfyuiv0.35.0-cuda12.8)
COMFY = "/opt/ComfyUI"
V = "/vol"
VOLUME_NAME = "avatar-weights-ltx25"
SECRET_NAME = "huggingface-ltx25"  # must contain HF_TOKEN; only the download function receives it
READY = "models/.ready_ltx25.json"
API_ON_VOLUME = "workflows/ltx2-5_long_video_workflow.api.json"
PORT = 8188

# Exactly the files setup.sh downloads (with its defaults DOWNLOAD_PROMPT_ENHANCER=1, DOWNLOAD_TEMPORAL_UPSCALER=1),
# official repos only. Sizes are from the Hugging Face API (2026-11-28) and are checked after download.
FILES = [
    ("Lightricks/LTX-2.5", "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", 21504034224),
    ("Lightricks/LTX-2.5", "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", 15372969374),
    ("Lightricks/LTX-2.5", "vae/ltx-2.5-video-vae-bf16.safetensors", 1472223346),
    ("Lightricks/LTX-2.5", "vae/ltx-2.5-audio-vae-bf16.safetensors", 364866540),
    ("Lightricks/LTX-2.5", "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", 995778752),
    ("Lightricks/LTX-2.5", "model_patches/ltx-2.5-duration-head-bf16.safetensors", 3843690),
    ("Lightricks/LTX-2.5", "latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors", 261944000),
    # Prompt enhancer. Off in the bundled workflow, but its CLIPLoader is validated, so the file must exist.
    ("Comfy-Org/gemma-4", "text_encoders/gemma4_e2b_it_int8_convrot.safetensors", 5199997904),
]

# Hard caps. Each function has retries=0, so a call can never cost more than (startup + timeout) x its rate.
GPU, GPU_CPU, GPU_MEM = "L40S", 4, (32768, 65536)  # memory request, limit (MiB); billed on max(request, usage)
GPU_STARTUP_S, GPU_TIMEOUT_S = 300, 1200  # README: ~2.5 min per chunk on 48 GB, plus ~37 GB of weights to load
DL_CPU, DL_MEM, DL_TIMEOUT_S = 4, 8192, 2700
EX_CPU, EX_MEM, EX_TIMEOUT_S = 4, 16384, 900
COMFY_BOOT_TIMEOUT_S = 300

app = modal.App("ltx25-avatar-test")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

dl_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_xet]==0.36.2")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0"})
    .add_local_python_source("ltx25_test")  # last step: Modal forbids build steps after add_local_*
)
# ComfyUI's requirements.txt leaves torch unpinned, so torch is installed first from the CUDA 12.8 index (the
# template's image is cuda12.8) and pip keeps it. The custom node pack has no requirements.txt.
_comfy_base = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.9.0", "torchvision==0.24.0", "torchaudio==2.9.0",
                 index_url="https://download.pytorch.org/whl/cu128")
    .run_commands(
        f"git clone --depth 1 --branch {COMFY_TAG} https://github.com/comfyanonymous/ComfyUI {COMFY}",
        f"pip install -r {COMFY}/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128",
        f"git clone {TEMPLATE_REPO} {TEMPLATE_DIR} && git -C {TEMPLATE_DIR} checkout {TEMPLATE_COMMIT}",
        f"cp -r {TEMPLATE_DIR}/custom_nodes/comfyui-ltx-longform {COMFY}/custom_nodes/",
    )
)
gpu_image = _comfy_base.add_local_python_source("ltx25_test")
export_image = (
    _comfy_base.pip_install("playwright==1.49.1")
    .run_commands("playwright install --with-deps chromium")
    .add_local_python_source("ltx25_test")
)


# ----------------------------------------------------------------------------- container helpers
def _container_s() -> float:
    return round(time.time() - T0, 2)


def _boot_comfy(input_dir: str, output_dir: str, cpu: bool):
    """Start ComfyUI as a child process of this call. It exits with the container; nothing stays up."""
    import collections
    import subprocess
    import sys
    import threading
    import urllib.request

    cfg = Path("/tmp/extra_model_paths.yaml")
    cfg.write_text("ltx25:\n  base_path: /vol/models\n" + "".join(
        f"  {k}: {k}\n" for k in ("diffusion_models", "text_encoders", "vae", "latent_upscale_models",
                                  "model_patches", "loras")))
    cmd = [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(PORT), "--disable-auto-launch",
           "--extra-model-paths-config", str(cfg), "--input-directory", input_dir, "--output-directory", output_dir,
           "--temp-directory", "/tmp/comfy-temp"]
    if cpu:
        cmd.append("--cpu")
    proc = subprocess.Popen(cmd, cwd=COMFY, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: collections.deque = collections.deque(maxlen=600)

    def pump():
        for line in proc.stdout:  # type: ignore[union-attr]
            line = line.rstrip()
            tail.append(line)
            print(f"[comfy] {line}", flush=True)

    threading.Thread(target=pump, daemon=True).start()
    t = time.time()
    while time.time() - t < COMFY_BOOT_TIMEOUT_S:
        if proc.poll() is not None:
            raise RuntimeError("ComfyUI exited during startup:\n" + "\n".join(list(tail)[-80:]))
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/system_stats", timeout=5).read()
            return proc, tail, round(time.time() - t, 2)
        except Exception:  # noqa: BLE001
            time.sleep(1)
    proc.kill()
    raise RuntimeError("ComfyUI did not answer within the boot timeout:\n" + "\n".join(list(tail)[-80:]))


def _get_json(path: str, timeout: float = 30):
    import json
    import urllib.request
    return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=timeout).read())


def _run_prompt(prompt: dict, proc, tail, timeout_s: float) -> dict:
    """Queue one prompt through ComfyUI's HTTP API (as longform_lipsync.py does) and wait for its history entry."""
    import json
    import urllib.error
    import urllib.request
    import uuid

    body = json.dumps({"prompt": prompt, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/prompt", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        pid = json.loads(urllib.request.urlopen(req, timeout=60).read())["prompt_id"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"ComfyUI rejected the workflow ({e.code}):\n{e.read().decode()[:4000]}") from None
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("ComfyUI crashed while rendering:\n" + "\n".join(list(tail)[-80:]))
        h = _get_json(f"/history/{pid}")
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error" or st.get("completed") is False:
                raise RuntimeError("Generation failed:\n" + json.dumps(st.get("messages"), indent=1)[-4000:]
                                   + "\n--- ComfyUI log tail ---\n" + "\n".join(list(tail)[-40:]))
            return h[pid]
        time.sleep(2)
    raise RuntimeError("Prompt did not finish before the in-container deadline")


def _ffprobe(path: str) -> dict:
    import json
    import subprocess
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_entries",
                          "stream=codec_type,codec_name,width,height,r_frame_rate,nb_read_packets,sample_rate,"
                          "channels,duration:format=duration", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


# ----------------------------------------------------------------------------- remote functions
@app.function(image=dl_image, volumes={V: vol}, secrets=[modal.Secret.from_name(SECRET_NAME, required_keys=["HF_TOKEN"])],
              cpu=DL_CPU, memory=DL_MEM, timeout=DL_TIMEOUT_S, retries=0, max_containers=1, scaledown_window=2)
def download() -> dict:
    """CPU only. Skip-if-present and resumable: each finished file is committed to the volume immediately."""
    import json

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    t, got, skipped = time.time(), [], []
    root = Path(V, "models")
    for repo, rpath, size in FILES:
        dest = root / rpath
        if dest.exists() and dest.stat().st_size == size:
            skipped.append(rpath)
            continue
        print(f"Downloading {repo}/{rpath} ({size / 1e9:.2f} GB) ...", flush=True)
        t1 = time.time()
        try:
            hf_hub_download(repo, rpath, local_dir=str(root))
        except (GatedRepoError, RepositoryNotFoundError):
            raise RuntimeError(f"No access to {repo}. Sign in to Hugging Face, open https://huggingface.co/{repo}, "
                               "accept the licence, and make sure the token in the Modal secret "
                               f"'{SECRET_NAME}' belongs to that account.") from None
        real = dest.stat().st_size
        if real != size:
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"{rpath}: {real} bytes, expected {size}")
        vol.commit()
        got.append({"file": rpath, "seconds": round(time.time() - t1, 1), "mb_s": round(size / 1e6 / max(1e-3, time.time() - t1), 1)})
        print(f"  done in {time.time() - t1:.0f} s", flush=True)
    files = {rpath: (root / rpath).stat().st_size for _, rpath, _ in FILES}
    info = {"seconds": round(time.time() - t, 1), "total_gb": round(sum(files.values()) / 1e9, 3), "downloaded": got,
            "skipped": skipped, "files": files, "template_commit": TEMPLATE_COMMIT}
    Path(V, READY).write_text(json.dumps(info, indent=2))
    vol.commit()
    return {**info, "container_total_s": _container_s()}


@app.function(image=export_image, volumes={V: vol}, cpu=EX_CPU, memory=EX_MEM, timeout=EX_TIMEOUT_S, retries=0,
              max_containers=1, scaledown_window=2)
def export_workflow() -> dict:
    """The template's 'Workflow -> Export (API)' step, done by ComfyUI's own frontend in headless Chromium (CPU).

    The bundled workflow is UI-format with a subgraph and dynamic inputs, so it is converted by the same code the
    browser uses (app.graphToPrompt) instead of a hand-written converter. Also proves that every node type in the
    workflow, including the comfyui-ltx-longform pack, loads on this ComfyUI version.
    """
    import importlib.metadata
    import json

    from playwright.sync_api import sync_playwright

    ui = json.loads(Path(TEMPLATE_DIR, WORKFLOW_FILE).read_text(encoding="utf-8"))
    Path("/tmp/in").mkdir(exist_ok=True)
    proc, tail, boot_s = _boot_comfy("/tmp/in", "/tmp/out", cpu=True)
    try:
        known = set(_get_json("/object_info", timeout=120))
        frontend_only = {"MarkdownNote", "Note", "Reroute", "PrimitiveNode"}
        sg_ids = {sg["id"] for sg in ui.get("definitions", {}).get("subgraphs", [])}
        types = {n["type"] for n in ui["nodes"]} | {n["type"] for sg in ui["definitions"]["subgraphs"] for n in sg["nodes"]}
        missing = sorted(types - known - frontend_only - sg_ids)
        if missing:
            raise RuntimeError(f"ComfyUI {COMFY_TAG} does not know these node types: {missing}")
        console: list[str] = []
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.on("console", lambda m: console.append(f"{m.type}: {m.text}"[:300]))
            page.goto(f"http://127.0.0.1:{PORT}/", wait_until="load", timeout=180_000)
            # Frontend 1.51.x lifecycle (GraphCanvas.vue): ComfyApp.setup() creates the graph, then registers node
            # types and runs extension setup hooks; only after it returns is `window.app` assigned. The startup
            # workflow restore then runs while the workspace store's `spinner` is true. Wait for both, so neither
            # unregistered node types nor the restore can affect our graph. (window.comfyAPI.app.app exists before
            # setup and must not be used as the readiness signal.)
            page.wait_for_function("() => { const a = window.app; return !!(a && a.isGraphReady && a.canvas && "
                                   "a.extensionManager && a.extensionManager.spinner === false); }",
                                   timeout=300_000, polling=500)
            res = page.evaluate("""async (wf) => {
                const app = window.app;
                await app.loadGraphData(wf, true, false, null,
                                        {deferWarnings: true, skipAssetScans: true, silentAssetErrors: true});
                const g = app.rootGraph;
                const nodes = g && g.nodes ? g.nodes : [];
                const p = await app.graphToPrompt(g);
                return {output: p && p.output, graphNodes: nodes.length,
                        unregistered: nodes.filter(n => !n.comfyClass && !n.isVirtualNode && !n.subgraph)
                                           .map(n => n.type)};
            }""", ui)
            browser.close()
        api = (res or {}).get("output")
        if not isinstance(api, dict) or not api:
            raise RuntimeError(f"Frontend export returned an empty prompt (graph nodes: {(res or {}).get('graphNodes')}, "
                               f"unregistered: {(res or {}).get('unregistered')}). Console:\n" + "\n".join(console[-40:]))
        need = {"LoadImage", "LoadAudio", "LTXLongformSplit", "LTXLongformWrite", "UNETLoader", "SamplerCustomAdvanced"}
        lacking = sorted(need - {n.get("class_type") for n in api.values()})
        if lacking:
            raise RuntimeError(f"Exported prompt ({len(api)} nodes) lacks {lacking}; subgraph not flattened? "
                               "Console:\n" + "\n".join(console[-40:]))
        unknown = sorted({n["class_type"] for n in api.values()} - known)
        if unknown:
            raise RuntimeError(f"Exported prompt uses unknown node types: {unknown}")
        stats = _get_json("/system_stats")
        meta = {"template_commit": TEMPLATE_COMMIT, "comfyui": stats.get("system", {}).get("comfyui_version"),
                "frontend": importlib.metadata.version("comfyui-frontend-package"), "nodes": len(api),
                "exported": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        dest = Path(V, API_ON_VOLUME)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(api, indent=1))
        dest.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
        vol.commit()
        return {"api": api, "meta": meta, "comfy_boot_s": boot_s, "console_tail": console[-20:],
                "container_total_s": _container_s()}
    finally:
        proc.kill()


@app.function(image=gpu_image, gpu=GPU, cpu=GPU_CPU, memory=GPU_MEM, volumes={V: vol}, timeout=GPU_TIMEOUT_S,
              startup_timeout=GPU_STARTUP_S, retries=0, max_containers=1, scaledown_window=2,
              single_use_containers=True)
def generate(prompt: dict, image_png: bytes, wav: bytes, key: str, stem: str, cond: dict | None = None) -> dict:
    """One queue item of the template's long-form workflow. For audio up to 12 s its Split node plans one chunk,
    so this item renders it, trims the extra frame, and its Write node muxes the original audio and stitches.
    Inputs and outputs live in /vol/runs/<key>, so a finished render can be collected from the volume later.
    `cond` (experimental QuokkaiLab variant only): mono speech window and placement; its ringmod70 conditioning
    copy is written as <stem>_cond.wav, while `wav` stays the clean soundtrack."""
    import json
    import subprocess
    import threading

    if not Path(V, READY).exists():
        raise RuntimeError("Weights missing: run `python -m ltx25_test download --approve-spend` first")
    run = Path(V, "runs", key)
    (run / "input").mkdir(parents=True, exist_ok=True)
    (run / "output").mkdir(parents=True, exist_ok=True)
    (run / "input" / f"{stem}.png").write_bytes(image_png)
    (run / "input" / f"{stem}.wav").write_bytes(wav)
    if cond is not None:
        from ltx25_test.quokka import make_cond
        (run / "input" / f"{stem}_cond.wav").write_bytes(make_cond(cond))
    (run / "prompt_api.json").write_text(json.dumps(prompt, indent=1))
    vol.commit()

    peak = [0.0]
    stop = threading.Event()

    def sample():  # nvidia-smi sees ComfyUI's memory, including CUDA overhead
        while not stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.split()
                peak[0] = max(peak[0], float(out[0]))
            except Exception:  # noqa: BLE001
                pass
            stop.wait(0.5)

    threading.Thread(target=sample, daemon=True).start()
    proc, tail, boot_s = _boot_comfy(str(run / "input"), str(run / "output"), cpu=False)
    try:
        t = time.time()
        _run_prompt(prompt, proc, tail, GPU_TIMEOUT_S - (time.time() - T0) - 30)
        render_s = round(time.time() - t, 2)
    finally:
        stop.set()
        proc.kill()
    import re
    executed = [float(x) for x in re.findall(r"Prompt executed in ([0-9.]+) seconds", "\n".join(tail))]
    final = run / "output" / f"{stem}.mp4"
    chunk = run / "output" / "ltx_longform" / stem / "chunk_0000.mp4"
    if not final.exists():
        raise RuntimeError(f"Workflow finished but {final.name} was not written. Log tail:\n" + "\n".join(list(tail)[-60:]))
    metrics = {"comfy_boot_s": boot_s, "render_wall_s": render_s,
               "comfy_prompt_executed_s": executed[-1] if executed else None,
               "peak_nvidia_smi_gb": round(peak[0] / 1024, 3), "container_total_s": _container_s(),
               "final_probe": _ffprobe(str(final)), "chunk_probe": _ffprobe(str(chunk)) if chunk.exists() else None,
               "template_commit": TEMPLATE_COMMIT, "comfyui": COMFY_TAG, "gpu": GPU,
               "log_tail": "\n".join(list(tail)[-120:])}
    (run / "result.json").write_text(json.dumps({k: v for k, v in metrics.items() if k != "log_tail"}, indent=1))
    (run / "comfy_log_tail.txt").write_text(metrics["log_tail"])
    vol.commit()
    return {"video_bytes": final.read_bytes(), "metrics": metrics}
