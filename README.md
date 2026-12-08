# AI Video Factory

**A local production workbench for turning channel-specific ideas into editable, long-form YouTube videos.**

Python · Tkinter · SQLite · FFmpeg · CapCut handoff · HyperFrames · Modal GPU experiments

Built around a practical production problem: narration, images, library footage and talking heads arrive at different times, while failed runs and repeated generation waste money. Video Factory saves progress between stages, keeps narration as the master timeline, and lets a creator finish the edit in a desktop editor.

> **Try it without accounts or GPU spend.** The included demo uses mock scripts, synthetic audio and clearly marked fixture images. Production uses your own providers and media. No credentials, cloned voices, private channel instructions, production footage or model weights are included.

## What it does

- **Channel profiles:** separate script instructions, voice settings, hosts, media libraries and visual styles.
- **Resumable production:** persist projects in SQLite, cache stage results, reuse saved narration, and replace individual scenes without rebuilding everything.
- **Voiceover queue:** prepare scripts and narration for several topics, then return later for visuals.
- **Narration-led planning:** assign scenes on a frame grid and control the intended share of talking-head footage.
- **25 background image slots:** add numbered images to a folder; the background covers the episode while video overlays sit above it.
- **Animated stills and footage matching:** bake pans/zooms with FFmpeg and match library clips using filenames, folder names and sidecar notes.
- **Editing handoff:** export numbered clips, a joined background reel, narration, subtitles and an overlay placement CSV for CapCut. A HyperFrames composition is another review path.
- **Budget-aware research:** preserve separate Modal runners and a reservation ledger for avatar experiments instead of hiding expensive work behind a button.

## Architecture

```mermaid
flowchart LR
    A[Topic + channel profile] --> B[Script]
    B --> C[Saved narration]
    C --> D[Timing + scene plan]
    D --> E[Images + footage library]
    D --> F[Talking-head clips]
    E --> G[Captions + composition]
    F --> G
    G --> H[FFmpeg export]
    G --> I[CapCut import folder]
    G --> J[HyperFrames preview]
    K[(SQLite + stage cache)] --- B
    K --- C
    K --- D
    L[Budget reservations] --- F
```

| Component | Responsibility |
| --- | --- |
| [`video-factory-app/factory`](video-factory-app/factory) | Desktop UI, project state, planning, image intake, library matching, rendering and editor handoff |
| [`voiceover-factory/vf`](voiceover-factory/vf) | Channel instructions, script providers, segmented narration, queueing, duplicate detection and resume |
| [`ai-video-factory/avatar_gpu`](ai-video-factory/avatar_gpu) | Avatar provider contract, Modal execution, caching, job recovery and budget ledger |
| [`ai-video-factory/tbdub_test`](ai-video-factory/tbdub_test) | Experimental TBDub Student pipeline |
| [`ai-video-factory/ltx25_test`](ai-video-factory/ltx25_test) | Experimental LTX-2.5 and QuokkaiLab conditioning variant |
| [`ai-video-factory/syncnet_eval`](ai-video-factory/syncnet_eval) | SyncNet evaluation and timing investigation helpers; upstream model setup is separate |

## Quick start: local demo

Use Python 3.11 and FFmpeg with the `subtitles` filter. The pinned Python dependencies are preserved from the production workspace.

```bash
python -m venv .venv
```

Activate it using `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux, then:

```bash
python -m pip install -r video-factory-app/requirements-dev.txt
python tools/run_demo.py
```

The demo writes into the ignored `data/demo/` folder and prints the MP4 path. Its audio is a test tone, not a generated human voice. It makes no paid provider calls.

![Frame from the offline fixture demo](docs/assets/demo-preview.jpg)

For the desktop interface:

```bash
cd video-factory-app
python -m factory.desktop
```

Tkinter must be available in your Python installation. Windows setup scripts and a macOS app launcher are also included. See [setup and production workflows](docs/GETTING_STARTED.md).

## A typical production session

1. Create a channel with instructions and your chosen script provider.
2. Import narration or generate it through an eligible configured provider.
3. Review the actual duration before committing to avatar generation.
4. Add numbered images and select your footage library.
5. Generate or import talking-head segments against the same narration.
6. Build the CapCut folder, place overlays using its cue sheet, review and export.

**The public source does not automate every external application.** Recent production also used an assistant to operate Google Flow, submit HeyGen Avatar III renders, inspect alignment and edit native CapCut projects. Those actions are documented in the [production case study](docs/CASE_STUDY.md); the portable application exports an import folder rather than relying on CapCut's private draft format.

## Engineering decisions

- **Narration is the clock.** Image and video replacements follow saved timing instead of generating a fresh voiceover during each edit.
- **Cheap work first.** Scripts, audio review, planning and placeholders can be prepared before paid avatar work.
- **Resume at the right boundary.** Input hashes and stage records distinguish a cache hit from a stale result.
- **Local editor compatibility.** Baking image motion into ordinary MP4s makes the result usable outside a code-based composition editor.
- **Measured claims.** Mock tests validate orchestration; they do not prove model quality, current service availability or future cloud cost.

## Validation and limits

[Validation notes](docs/VALIDATION.md) record local checks and explain what CI covers. [Provider and model notes](docs/PROVIDERS.md) separate the usable local path from experimental integrations.

- The legacy HeyGen narration adapter targets a dated free-model promotion and enforces its configured deadline. Use existing narration for a provider-independent setup; this repository does not promise free HeyGen usage.
- Caption timing in the main pipeline is estimated from audio segments and pauses. Word-accurate alignment is a separate production step.
- GPU experiments need their own model licences, weights, cloud account and explicit spend approval. Nothing is deployed or generated by installation or tests.
- Desktop launchers, external app interactions and experimental GPU quality are not certified by headless CI.
- Original project files are a production prototype: some experimental entry points retain historical names for compatibility.

## Development

```bash
python -m pip install -r voiceover-factory/requirements-dev.txt
python -m pip install -r ai-video-factory/requirements-dev.txt
python tools/run_checks.py
```

CI runs the three existing test suites with mocked services plus a publication scan. The working production workspace was preserved; this repository is a sanitized source snapshot with new portfolio documentation and release tooling.

See [contributing](CONTRIBUTING.md), [security](SECURITY.md) and [third-party notices](THIRD_PARTY_NOTICES.md). Original code is published for portfolio inspection without an additional general-purpose licence; separately attributed third-party material retains its own terms.
