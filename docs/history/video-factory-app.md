> Historical implementation notes. For current setup and verified behavior, start with the root README. Provider promotions, rates, model availability and local validation notes below are historical.

# Video Factory App (long-form YouTube pipeline)

Turns a topic into a finished, captioned 16:9 MP4 with chapters, using plain Python commands.
It reuses `../voiceover-factory` (package `vf`) for channel script settings, script generation and HeyGen narration.
The production command can generate TBDub avatars through the sibling Modal runner, check lip sync locally,
and use numbered images for both HyperFrames and the final FFmpeg export.

Stages (each one is cached and resumable):

```
script -> voice -> timing -> plan -> assets -> captions -> graphics -> render -> export
```

## Setup

From the repository root, `setup_windows.bat` creates `video-factory-app\.venv`, installs `requirements-dev.txt`
and runs the tests. Manual setup:

```powershell
cd video-factory-app
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env        # then fill in only the keys you need
.\.venv\Scripts\python.exe -m factory check
.\.venv\Scripts\python.exe -m factory demo      # mock providers, no network, no cost (about 20 s)
```

FFmpeg is located through `FFMPEG_PATH`, then PATH, then the bundled `imageio-ffmpeg` binary.

Keys:

| Key | File | Used for |
|---|---|---|
| `HEYGEN_API_KEY` | `../voiceover-factory/.env` (or this `.env`) | narration with `tts: heygen` |
| `LLM_API_KEY` (name set by `script.llm.api_key_env`) | `.env` | scripts with `llm_provider: openai_compatible` |
| `IMAGE_API_KEY` (name set by `providers.image_api_key_env`) | `.env` | images with `image: openai_images` |

Keys are never written to logs or exports. The export stage scans its outputs for secret values.

## Channels

Each channel is one editable JSON file: `data/channels/<id>.json`.

```powershell
# New channel
python -m factory channel new --id money --name "Money Basics" --instructions-file money_instructions.txt `
  --voice <heygen_voice_id> --host "Alex" --minutes 12 --talking-head 0.30 `
  --llm-provider openai_compatible --llm-model gpt-4.1-mini --llm-base-url https://api.openai.com/v1 `
  --tts heygen --image mock

# Or copy script settings from an existing voiceover-factory channel
python -m factory channel new --id money --name "Money Basics" --from-vf money

python -m factory channel list
python -m factory channel show --id money
python -m factory channel validate --id money
```

Profile fields:

- `script`: the voiceover-factory `ChannelConfig`, which holds master instructions, reference scripts, audience,
  `video_minutes`, `words_per_minute`, `voice_id`, research and the LLM (`openai_compatible`, `kiro_cli` or `manual`).
- `hosts`, `default_host`: name, lower-third title, a voice id that overrides `script.voice_id`, and reference
  images and videos kept for avatar work later.
- `style`: fonts, colours, the image style prompt, Ken Burns motion, chapter cards, lower third, keyword
  callouts, and `captions` (font, size, line length, cue length, colours).
- `mix`: `talking_head_ratio` (default 0.30) with `tolerance`, scene length limits, and how B-roll time is split
  between images, AI-video placeholders and graphics.
- `providers`: `llm` (`channel` or `mock`), `tts` (`heygen`, `existing` or `mock`), `image` (`openai_images`,
  `mock` or `none`), the image model, size and URL, and your per-image and per-LLM-call cost estimates.
- `audio`: optional music (`music_license` is required when it is set), music volume, ducking, loudness target
  (−14 LUFS, −1 dBTP by default).
- `render`: resolution, fps, CRF, x264 preset, `graphics_engine` (`auto`, `hyperframes` or `ffmpeg`).
- `budget.max_usd_per_video`: paid calls are refused once the estimate would exceed this.

## Making videos

### CapCut handoff

Select a saved project, add the numbered stills, and click **Build CapCut folder**. The app bakes
the zooms and pans into 25 numbered MP4s and saves a prejoined background reel, narration, captions,
and any available muted foreground video with placement times. Click **Open CapCut folder**.
Import the individual clips for separate edits, or use the reel and narration at the start of the timeline.
Use the placement CSV for foreground clips. No HyperFrames render or avatar generation is started.

### Mac video-library workflow

Copy the workspace source to the Mac. Install Python with Tk, FFmpeg with the subtitles filter, and
Node.js 22 or later. Run `bash setup_mac.sh` from the workspace root once. After that, double-click
**Video Factory.app** in Finder. Library mode does not need Modal, Windows virtual environments, or
SyncNet. Install and authenticate your script provider on the Mac. Enter the HeyGen API key in the
masked field in **Channels & avatars**.

In **Channels & avatars**, give each channel its own instructions, HeyGen voice, script provider, and
**Video library folder**. A host reference video is optional when a library folder is selected.
Start a new project from its title. The factory matches narration against filenames, subfolder names,
and optional same-name `.txt` notes (for example `cutting-fabric.mp4` and `cutting-fabric.txt`).
Matched footage is muted. Unmatched scenes and the image portion use numbered stills or placeholders.
Use **Open Studio** to review the timeline, drop images into the project folder, and click
**Resume / export** to finish the MP4. **Allow placeholders in export** gives you an early preview.

Windows project databases contain absolute paths. Start with fresh project data on the Mac and
reselect any imported channel's library path.

### Windows desktop app

Double-click `Open Video Factory.vbs` in the workspace root. Use **Channels & avatars** to select a host
reference video, HeyGen voice and optional script model for each channel. In **Produce video**, select a
channel and enter a topic. Start the project, review its measured narration length, and authorize the
avatar budget when ready. The buttons open the image folder, cue sheet, HyperFrames Studio and export.
Keep the app open during production. Use **Resume / export** to pick up a saved project after adding images.
Use **Queue voiceovers** to paste multiple titles for the selected channel. The queue stops each project
after saving the script and narration. Later, open the same saved project to build the timeline, place
avatars, or export. Saved narration is reused even if the channel's voice provider settings change.

For Kiro scripts, select **Kiro** as the script provider and use `claude-opus-5.5`. Enter the
Kiro key in the masked provider key field and save the channel. The key is stored in the local
`.env` file as `KIRO_API_KEY`. Kiro CLI must be installed on the PC, and the selected model
must be available to the account associated with the key.

### Production command

Run these from `video-factory-app` with its Python environment active. Create each channel profile once with
its own instructions. Set its host video and HeyGen voice, then select an available script model for autonomous
script generation. Set the matching API key as an environment variable or in the local `.env` file.

```powershell
python -m factory avatar --channel wiyona --host-id host --host-name Wiyona --video "D:\hosts\wiyona.mp4" --voice YOUR_HEYGEN_VOICE_ID --heygen
python -m factory avatar --channel other --host-id presenter --video "D:\hosts\presenter.mp4" --voice OTHER_HEYGEN_VOICE_ID --heygen --llm-model YOUR_MODEL
python -m factory produce --channel wiyona --topic "Your topic" --script "your-script.txt"
python -m factory produce --project PROJECT_ID --approve-spend 2
python -m factory produce --project PROJECT_ID
```

Omit `--script` when the channel has a configured script model. You can also supply an existing narration
with `--voiceover`. The command pauses before avatar spend when the narration differs by more than 5% from the
target. Use `--accept-runtime` to proceed with the measured length. The USD amount is a ceiling for the project's
Modal avatar ledger, bounded by the channel's per-video cap. Resume the same project to reuse measured clips.
For a different host or narration after avatar generation, create a fresh project so old clips cannot be reused.

Drop numbered JPEG, PNG, or WebP files (`01`–`25`) into the project's `broll_images` folder. The cue sheet
lists the 25 background slots. They cover the whole episode without gaps, while avatar and library videos
play above them. Resume the project to render the images. Use `--allow-placeholders` for a preview with missing
B-roll. Filled stills alternate between gentle zooms and pans in Studio and the MP4. Set `style.ken_burns`
to false in a channel profile to disable image motion.
The root `index.html` is the editable HyperFrames composition. Launch Studio with
`hyperframes preview <project-directory>`. For live intake while Studio is open, run the SyncNet environment's
Python against `../ai-video-factory/syncnet_eval/wiyona_finish.py <project-directory> --watch`.

The production command requires the existing Modal and SyncNet Windows environments under `ai-video-factory`.

```powershell
# One video
python -m factory new --channel money --topic "Why your savings account loses money"
# You can supply a finished script ('## Title' lines mark chapters) and/or your own narration:
python -m factory new --channel money --topic "..." --script my_script.md --voiceover narration.wav

# Batch: one project per line, near-duplicate topics are skipped unless --force
python -m factory topics --channel money --file topics.txt

python -m factory run                         # all queued projects, all channels
python -m factory run --channel money --limit 5
python -m factory run --project <id>          # one project; resumes where it stopped
python -m factory run --project <id> --until-stage plan      # stop early to review the scene plan
python -m factory run --project <id> --from-stage assets     # force re-run from a stage
python -m factory run --retry-failed

python -m factory status                      # queue overview
python -m factory status --project <id>       # stages, errors, recent events, spend
python -m factory scenes --project <id>       # scene list with asset status
python -m factory costs [--project <id>]
```

If the run is interrupted, run it again. Stages whose inputs have not changed are skipped. HeyGen narration
resumes per segment, and generated images are cached by prompt in `data/cache/images`.

## Project output

`data/projects/<channel>-NNNN-<slug>/`:

- `script/`: the script and its prompts
- `audio/`: narration
- `timeline/`: `words.json`, `sentences.json`, `plan.json` and `manifest.json` (scene → asset)
- `exports/<id>.mp4`: the final video
- `exports/captions.srt` and `exports/chapters.txt`: paste these into YouTube
- `exports/avatar_jobs.json` and `exports/ai_video_jobs.json`: every placeholder scene with its exact start, end,
  duration, narration text, host and prompt, ready for the avatar or AI-video tool
- `exports/production_report.json`: stage timings, QC results, costs, and which outputs are fixtures or placeholders

## Replacing placeholder footage

```powershell
python -m factory scenes --project <id>                              # find the scene id, e.g. sc004
python -m factory replace --project <id> --scene sc004 --file C:\clips\sc004_avatar.mp4
python -m factory run --project <id>
```

The file is copied to `replacements/sc004.mp4`. Only that scene is re-rendered; the other scene clips come from
cache and the final pass runs again. A video replacement is cut to the scene duration, or looped if it is shorter,
so deliver clips at least as long as `duration` in `avatar_jobs.json`. Files that are not 16:9 are scaled and
centre-cropped to fill the frame. Images in B-roll image scenes get Ken Burns motion. Replacement audio is ignored; the narration
track is always used. In the verified demo, one replacement re-rendered 1 scene and reused 8.

## Graphics (HyperFrames)

The graphics stage always writes a HyperFrames composition (`graphics/composition.html`). It renders that
composition only if the HyperFrames CLI is installed locally; nothing is downloaded automatically.

```powershell
cd video-factory-app
npm.cmd install --prefix tools hyperframes@0.9.104
```

Without the CLI, or with `graphics_engine: ffmpeg`, the lower thirds, chapter cards and keyword callouts are drawn
as PNGs and faded in by FFmpeg. `python -m factory check` shows which engine is available.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Limitations

- **Timing is estimated.** HeyGen returns one duration per segment and no word timestamps. Words are spread by
  character count and sentence boundaries are snapped to detected pauses. `timeline/words.json` records this as
  `alignment_source`. Caption drift has not been measured against real speech. Forced alignment would need a
  model download and is not included.
- **TTS after 30 Nov 2026.** The free HeyGen voice offer ends then, and vf refuses paid models. After that date use
  `tts: existing` (record or generate narration elsewhere and pass `--voiceover`). ElevenLabs is not implemented.
- **HyperFrames rendering is unverified.** Only the FFmpeg graphics path has been rendered and checked.
- **Real providers are unverified.** The real HeyGen, LLM and image calls reuse tested vf code or follow the
  OpenAI images API, but this app has only been run end to end with mock providers.
- **Mock output is labelled.** Mock scripts, tones and images are marked as fixtures in the report, and placeholder
  scenes carry a hazard border with "PLACEHOLDER" on every frame.
