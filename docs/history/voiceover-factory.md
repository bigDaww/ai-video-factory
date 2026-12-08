> Historical implementation notes. For current setup and verified behavior, start with the root README. Provider promotions, rates, model availability and local validation notes below are historical.

# Multi-Channel Voiceover Factory

Local batch tool: topics or finished scripts in, saved scripts and HeyGen voiceovers out.
Built for the free HeyGen Voice Turbo promotion (ends **November 30, 2026**, no time zone given by HeyGen).

## Safety rules enforced in code
- The only endpoint that generates audio is `POST https://api.heygen.com/v3/models/audio/tts`, and the only model it will send is `heygen-voice-1-turbo-free`. Any other model raises an error before a request is made. Avatar, video and every other HeyGen endpoint are not implemented.
- HeyGen documents that a free request never switches to a paid model. A 402 response stops the whole batch.
- After the deadline, audio runs are refused (`VF_ENFORCE_DEADLINE=true`). The default deadline is the earliest possible end of Nov 30 anywhere (`2026-11-30T23:59:59+14:00`). Override with `VF_PROMO_DEADLINE`.
- The API key is read from `.env`, sent only in the `X-Api-Key` header to `api.heygen.com`, never to the audio download host, and removed from logs and error text. `.env` is in `.gitignore`.

## Install (Windows, PowerShell)
```powershell
cd voiceover-factory
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put HEYGEN_API_KEY in .env
python -m vf check          # key, FFmpeg, deadline; generates no audio
```
FFmpeg: `requirements.txt` installs `imageio-ffmpeg`, which ships an FFmpeg binary, so nothing else is needed. If you prefer your own, put `ffmpeg` on PATH or set `FFMPEG_PATH`.

## Step 1: prototype, one real voiceover
```powershell
python -m vf voices --language en                 # pick a voice_id (public voices)
python -m vf speak --text-file my_script.txt --voice <voice_id> --language en
```
Writes `script.txt, voiceover.mp3, voiceover.wav, research_sources.json, metadata.json, generation_log.json` under `data/prototype/<timestamp>/`.

## Step 2: channels and batches
```powershell
python -m vf channel add --id home --name "Home & Garden" --instructions-file home_instructions.md `
    --reference ref1.txt --reference ref2.txt --audience "US homeowners 50+" --language en `
    --minutes 10 --voice <voice_id> --output-dir D:\voiceovers\home `
    --llm-provider openai_compatible --llm-base-url https://YOUR-ENDPOINT/v1 --llm-model YOUR-MODEL --llm-key-env LLM_API_KEY
python -m vf topics --channel home --file topics.txt          # duplicates are skipped and recorded
python -m vf scripts --channel home .\finished_scripts\       # optional: bypass generation
python -m vf run --concurrency 1                              # resumes automatically after any interruption
python -m vf status
python -m vf pause | resume | stop
python -m vf run --retry-failed
python -m vf approve <id>                                     # release a script held as a repeat
```
Repeat `channel add` with the same `--id` to edit; omitted options keep their saved values. Unlimited channels.

Providers: `openai_compatible` (any `/chat/completions` endpoint), `kiro_cli` (runs `kiro-cli chat --v3 --no-interactive`, key in `KIRO_API_KEY`, see https://kiro.dev/docs/cli/headless/), or `manual` (import scripts only).

Your channel instructions are sent verbatim as the system prompt. The only text added is a technical output contract (plain narration between markers) plus topic, audience, target length, research and reference scripts.

## Dashboard (last step)
```powershell
streamlit run app.py
```
Pages: Overview, Channels (instructions upload, voice picker, test audio), Topics & scripts, Run (start, pause, resume, stop, live log), Voiceovers (play, download), Logs. The sidebar shows time left until the deadline. Batches run in a separate process, so closing the browser does not stop them.

## Output per video
`<output_dir>/<id>-<slug>/` contains `script.txt`, `voiceover.mp3`, `voiceover.wav`, `research_sources.json`, `metadata.json` (duration, voice ID, channel ID, topic, generation date), `generation_log.json`, and `segments/` (per-segment WAVs used for resuming).

## How it behaves
- **Script saved first.** `script.txt` is written before any audio request.
- **Splitting.** Scripts are cleaned for speech (headings dropped, Markdown and `[bracketed]` text removed from what is sent, never from the saved script), then split at paragraph boundaries, then sentences, then words, at most 9,000 characters per request (HeyGen limit 10,000). Paragraphs are packed greedily to keep joins few.
- **Voice consistency.** One voice and one seed per video, and each segment sends the previous request IDs (`previous_request_ids`, max 3). If HeyGen rejects an optional field for a voice, it is dropped for the run and logged.
- **Merging.** FFmpeg gives each segment a 15 ms fade and a 150 ms pause, normalises to 44.1 kHz mono, joins losslessly, then encodes the MP3 (128 kbps).
- **Rate limits.** Default 20 requests/minute (HeyGen documents 30 per member; the setting is capped at 30). Concurrency defaults to 1, maximum 4 (this cap is mine, not HeyGen's). Segments inside a video run in order, so concurrency applies across videos. 429 and 5xx retry with exponential backoff and jitter and honour `Retry-After`; 6 attempts by default.
- **Fatal errors.** 401, 402 and 403 (and LLM authentication errors) stop the batch immediately. The video goes back to its previous state, finished segments are kept.
- **Resume.** Audio is downloaded right after each response. Re-running skips finished segments whose text, voice and seed are unchanged. Interrupted videos are picked up on the next `run`. HeyGen's stitching context lasts two hours; after a longer gap the next segment is generated without it.
- **Duplicates.** Topics are compared by normalised word overlap (80%). Scripts are compared by shared 5-word phrases (20% of the shorter script); matches are held as `needs_review` before any audio is spent.
- **Research.** `none`, `notes` (pasted text), or `search` (Brave Search API, needs `BRAVE_API_KEY`). Sources are stored with URL, retrieval time and excerpt. LLM answers are never stored as sources.

## Tests
```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```
The tests use **mock** HeyGen and LLM servers (`tests/conftest.py`). They check request shape, error handling, resume, rate-limit behaviour and secret redaction. They do not prove the real API accepts these requests.

## Not verified here (needs your key)
- No real HeyGen call has been made from this build environment. First run `python -m vf check`, then `python -m vf speak ...` with a short text and listen to the result.
- `kiro_cli` and Brave Search adapters follow the documentation but were not run against live services.
- HeyGen documents `seed`, `speed` and `previous_request_ids` for instant voices. Whether public voices accept them is unconfirmed; the app drops a rejected optional field automatically and logs it.
