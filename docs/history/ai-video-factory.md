> Historical implementation notes. For current setup and verified behavior, start with the root README. Provider promotions, rates, model availability and local validation notes below are historical.

# AI Video Factory: Modal avatar GPU benchmark

Standalone benchmarks for **SoulX-FlashHead Lite** (L4), **SoulX-FlashHead Pro** (L4) and **InfiniteTalk**
(L40S), behind a provider interface (`avatar_gpu/provider.py`) that the video pipeline can call later.
Input: a host image and a WAV/MP3 voiceover. Output: a 10-second MP4 downloaded to `data/clips/`, plus a
benchmark report in `data/benchmarks/`.

## Status
**FlashHead Lite ran for real on an L4 on 2026-11-27.** It produced a 10 s 512x512 clip with 9.1 s inference,
6.0 GB peak VRAM and about $0.018 compute. The report is in `data/benchmarks/flashhead-lite_c51f7f90c9.md`.
FlashHead Pro and InfiniteTalk have still never run on a GPU. The notes below describe the original offline build.

No Modal credentials were available where this was built, so no GPU job ran there. What was verified:
- 26 unit tests pass. They fake Modal, so they test the budget guard, caching, cost math and provider logic only.
- Both model repos (pinned commits) import under a faked GPU with the pinned dependency sets, and the exact
  arguments the runners build parse with each repo's own argument parser. This caught one real failure:
  the FlashHead requirements allow `xfuser` 0.8.0, which breaks with torch 2.7.1. The image pins 0.4.3.
- `modal_app.py` loads and Modal accepts the decorator settings (SDK 1.6.4).

What is **not** verified, so the first GPU run may still fail: the Modal image builds, the weights download,
CUDA kernels on L4/L40S, and every number in the report. Failures cost at most the job's cap (see below).

## Cost controls (all enforced in code)
- GPU functions are on demand: `min_containers` is never set (0), `max_containers=1`,
  `single_use_containers=True`, `scaledown_window=2`, `retries=0`. Nothing is deployed or kept warm by the benchmark.
- Every function has a hard `startup_timeout` and `timeout`. Worst case per job = those timeouts x (GPU + CPU + memory rate):

| Model | GPU | Hard caps | Worst case |
|---|---|---|---|
| flashhead-lite | L4 | 420 s + 300 s | $0.198 |
| flashhead-pro | L4 | 420 s + 600 s | $0.280 |
| infinitetalk-fast | L40S | 900 s + 1200 s | $1.472 |
| infinitetalk-standard | A100-80GB | 900 s + 1500 s | $2.047 |

- `budget.py` reserves the worst case **before** anything is sent and refuses if it would pass the cap.
  Caps: Pro + InfiniteTalk share **$3.00**; Lite has **$1.00** (both user-approved; change in `budget.py`).
  After a run the reservation is replaced by the measured estimate. `python -m avatar_gpu ledger show` lists it.
- Every paid command needs `--approve-spend`. Without it you get a dry-run plan. Identical inputs are never re-run (cache), and a
  failed job is never retried automatically.
- Rates are from a third-party summary of Modal's pricing (the official page did not show the GPU table). Check them on your account
  and, if different, put them in `data/rates.json`. All costs here are estimates; your Modal usage page is the source of truth.
- Not counted in the cost estimate: image build time, weight downloads (tracked separately in the ledger), **volume storage**
  (InfiniteTalk's weights are about 92 GB; check Modal's storage billing, and delete the volume after testing, see Cleanup) and egress.

## Setup (Windows PowerShell)
```powershell
cd ai-video-factory
py -3.11 -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
modal token new          # opens a browser; or set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET
python -m avatar_gpu check
```

## Runbook
```powershell
# 1. FlashHead Lite on L4. Weights ~8 GB, CPU-only download.
python -m avatar_gpu weights download flashhead-lite --approve-spend
python -m avatar_gpu plan flashhead-lite
python -m avatar_gpu bench flashhead-lite --image host.png --audio voiceover.mp3 --approve-spend

# 2. FlashHead Pro on L4 (weights share the same volume)
python -m avatar_gpu weights download flashhead-pro --approve-spend
python -m avatar_gpu bench flashhead-pro --image host.png --audio voiceover.mp3 --approve-spend

# 3. InfiniteTalk (about 92 GB download, then the fast profile on L40S)
python -m avatar_gpu weights download infinitetalk-fast --approve-spend
python -m avatar_gpu bench infinitetalk-fast --image host.png --audio voiceover.mp3 --approve-spend

python -m avatar_gpu ledger show
```
**MuseTalk 1.5 video dubbing (L4, $0.50 group `musetalk`).** Prepared but never run on a GPU.
```powershell
python -m avatar_gpu weights download musetalk-v15 --approve-spend      # ~4.4 GB, CPU only; also builds the image
python -m avatar_gpu bench musetalk-v15 --video host.mp4 --audio narration.wav --approve-spend
```
Only the lower face is regenerated (256x256) and pasted back into each source frame. Framing, background, body and
hands are the reference's own pixels, and the output keeps the reference resolution (downscaled only above 1920 px wide).
The reference must be 16:9, at least as long as the narration, with the face visible in every frame.
Licence: code and weights MIT, but the NOTICE asks you to clear commercial use with the HDTF dataset owner.

**InfiniteTalk is paused** (`registry.PAUSED`): plans and dry runs work; paid runs and weight downloads are refused.

**InfiniteTalk video-to-video (16:9 host video + new voiceover).** Prepared but never run on a GPU.
```powershell
python -m avatar_gpu weights download infinitetalk-fast --approve-spend          # once: ~93 GB, CPU only
python -m avatar_gpu plan infinitetalk-fast --resolution 720                      # free
python -m avatar_gpu bench infinitetalk-fast --video host.mp4 --audio vo.wav --resolution 720 --approve-spend
python -m avatar_gpu bench infinitetalk-fast --host-library hosts\channel_a --audio vo.wav --resolution 720 --approve-spend
```
The reference is converted locally to 25 fps H.264 at the model's size: `480` gives 896x448 and `720` gives 1280x704.
It must be 16:9 and at least as long as the voiceover. `--crop-anchor top` keeps head room when the frame is cropped.
The model reads one reference frame at the start of each ~2.2-2.9 s chunk and generates the motion in between, so it
follows the reference's pose and camera loosely, not frame for frame (InfiniteTalk README, "V2V generation").
`--host-library` picks the least-used eligible clip in a channel folder and counts its use after submission.
`infinitetalk-standard` (40 steps) is prepared, but the ledger refuses it at the $3 cap (worst case $6.40 at 480).

**Monitoring and reconnecting.** `bench` waits for the job inside one Python process. It long-polls the Modal
FunctionCall and writes progress, including the container's own log lines, to `data/logs/monitor.log`. Each submitted
call is recorded in `data/jobs/<call id>.json`, and the ephemeral app runs detached, so the job keeps going if your
terminal closes. Before submitting, `bench` reconnects to any unfinished job for that model, so it never starts a
second GPU job.
```powershell
python -m avatar_gpu jobs                       # submitted calls and their ledger state
python -m avatar_gpu resume                     # reconnect to the newest unfinished job (no new spend)
python -m avatar_gpu recover --job-id fc-... --approve-spend   # CPU-only collection of a finished call
```
Modal keeps results for 7 days after a call finishes.

The first run of each image builds it on Modal (CPU only, many minutes). A 10-second clip is trimmed from the start of the audio.
Output: `data/clips/<hash>.mp4`, report `data/benchmarks/<model>_<hash>.{json,md}`.

## What each report records
Startup (container boot to ready, model load, imports), inference time (CUDA-synchronised, per chunk for FlashHead), peak VRAM
three ways (PyTorch allocated, PyTorch reserved, `nvidia-smi` sampled at 4 Hz), output resolution/fps/duration/size, client wall time vs
billed container time, estimated cost (low/high), GPU/driver/torch versions, and pinned code revisions.

## Model notes (from the authors' docs)
- **FlashHead Lite/Pro**: audio-driven portrait, 512x512 @ 25 fps, no body, hands or text control. Weights are bf16 in the repo.
  The benchmark runs **eager mode** (no `torch.compile`, no FP8) because the repo's defaults add minutes of GPU startup and need vLLM.
  The authors' speed claims are for an RTX 4090 with those optimisations on, so expect slower results on L4.
  Licence: DiT Apache-2.0; **Lite's LTX VAE is Open-RAIL-M** (use restrictions apply); Pro is fully Apache-2.0.
- **FlashHead Pro on L4** is my assumption (24 GB, 1.3B model). It is unconfirmed until run; `--gpu L40S` overrides.
- **InfiniteTalk 14B**: head/body/expression motion and a text prompt; hand gestures are not claimed. `infinitetalk-fast` mirrors the
  community Modal setup (FusionX LoRA, 8 steps, TeaCache); the README warns the LoRA can weaken identity and shift colour.
  `infinitetalk-standard` (40 steps) is slower and may not fit the $3 budget; the ledger will refuse it if it does not.
  Whether InfiniteTalk fits $3 with Pro is unknown until measured.

## Using it from the video pipeline
```python
from avatar_gpu.modal_provider import ModalAvatarProvider
from avatar_gpu.provider import GenerationRequest
from avatar_gpu import media

with ModalAvatarProvider("flashhead-lite", mode="ephemeral") as p:      # or mode="deployed"
    host = p.prepare_host("host.png")
    wav, sha, secs = media.prepare_audio("scene_012.wav", 10)
    h = p.submit_generation(GenerationRequest("flashhead-lite", host, wav, sha, secs, scene_id="scene_012"))
    while p.get_status(h).state == "running": ...                       # poll
    clip = p.download_result(h)                                         # clip.path -> HyperFrames composition
```
For unattended production use `modal deploy -m avatar_gpu.modal_app` once and `mode="deployed"`, so jobs survive a restart of your
app. Deploying creates no idle charges (no warm containers). Same budget guard and caching apply.

## Cleanup
```powershell
modal volume delete avatar-weights-infinitetalk     # about 92 GB
modal volume delete avatar-weights-flashhead
modal app list                                      # confirm nothing is running or deployed
```

## Layout
`avatar_gpu/provider.py` interface | `modal_provider.py` Modal implementation | `modal_app.py` images, volumes, GPU classes |
`runners/` container-side code | `budget.py` ledger | `rates.py` costs | `registry.py` model facts | `bench.py`, `cli.py` |
`images/*.freeze.txt` dependency pins (installed with `--no-deps`).
