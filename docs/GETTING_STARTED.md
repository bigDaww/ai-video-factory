# Setup and production workflows

## Prerequisites

- Python 3.11 is the baseline. Tkinter is needed for the desktop UI.
- FFmpeg is required. A full build with `subtitles`, `zoompan` and the required codecs is recommended. The Python code can fall back to imageio-ffmpeg for some workflows.
- Node.js and HyperFrames are optional for the local FFmpeg/CapCut path. The supplied macOS setup script installs its pinned HyperFrames version.
- CapCut desktop is a separate application. It is not bundled or installed here.

## Windows

Run `setup_windows.bat` to prepare the three component environments and run their tests. This can install Python dependencies, but it does not launch paid jobs or download model weights. Double-click `Open Video Factory.vbs` afterward.

For the smallest demo setup, use the virtual environment and `tools/run_demo.py` in the root README instead.

## macOS

Install Python with Tk support, FFmpeg and Node.js/npm. Run `bash setup_mac.sh`, then open the generated `Video Factory.app`. Use library mode or existing media; the Windows-specific production helpers and existing Windows environments are not portable to the Mac.

The launcher is included, but this public snapshot has only been checked locally on Windows. Reselect all media paths when moving between machines.

## Configure a channel

In the UI, open **Channels & avatars**. Give the channel an ID, instructions, a script provider and an eligible voice or existing narration workflow. Select your video-library folder if you already have clips. Library matching uses filenames, directories and optional same-name `.txt` descriptions, not a visual embedding model.

For a completely offline sample channel:

```bash
cd video-factory-app
python -m factory channel new --id sample --name "Sample Channel" --instructions-file ../examples/channel-instructions.txt --llm mock --tts mock --image mock
```

For scripts from an OpenAI-compatible endpoint, choose `openai_compatible`, configure its base URL and an actual model available in your account, and put its key into a local `.env`. Kiro support uses the separately installed CLI and your own entitlement. The source preserves an old default model name; override it with an available model rather than assuming that default is supported.

## Existing narration: provider-independent path

```bash
python -m factory channel new --id sample --name "Sample Channel" --instructions-file ../examples/channel-instructions.txt --tts existing --image none
python -m factory new --channel sample --topic "Your topic" --script your-script.txt --voiceover narration.wav
python -m factory run --project YOUR_PROJECT_ID --until-stage captions
```

Use a fresh ID or edit the existing profile if `sample` is already configured. In the desktop UI, select the saved project to resume it.

## Image intake and editing

Fill the project's `broll_images/` folder with `01.jpg` through `25.jpg` (PNG/WebP are also accepted). Slots cover the full background timeline. Talking heads and matched library footage sit above that background. Animation can be disabled in the channel profile.

**Build CapCut folder** exports numbered MP4s with motion, `Background reel.mp4`, `Narration.wav`, captions and `Overlay placement.csv`. Import the reel and narration at timeline zero, or import the numbered clips for separate editing. Use the CSV to position foreground clips. The handoff does not claim to create a native CapCut project automatically.

For HyperFrames, use the generated project composition with a separately installed CLI. The FFmpeg export is the independently testable rendering path.

## Deferred avatar work

**Queue voiceovers** stops after script and narration preparation. Later, resume the same project to avoid regenerating narration. The production wrapper pauses when narration length differs materially from the target and before explicitly approved GPU spend.

For a HeyGen or manually generated talking-head clip, drive generation with the original selected audio, retain the returned file, align it against that audio, and place muted video over the master narration. The recent case study explains this production method. The generic application does not contain the chat assistant's credentials or private connector session.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `No module named dotenv` | Run from the environment where `requirements.txt` was installed |
| GUI does not open | Confirm Tkinter is installed and the launcher points to the prepared environment |
| Saved project has old media paths | Reconfigure the channel/library and use a new project after changing hosts or narration |
| HeyGen generation is refused | The legacy adapter has a promotion deadline and never silently switches to a paid model |
| Placeholder on timeline | Add the numbered image or scene replacement, then resume the same project |
| Open budget reservation | Inspect the real cloud job and settle the ledger using measured cost; do not invent a charge to bypass the guard |

Detailed historical command references are retained under `docs/history/`. They are not current service pricing or availability guarantees.
