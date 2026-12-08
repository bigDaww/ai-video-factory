# Video Factory desktop and pipeline

This component provides the Tkinter interface, channel profiles, resumable SQLite pipeline, narration-led planning, 25 numbered background slots, footage-library matching, FFmpeg exports and CapCut import folders.

Start with the [repository README](../README.md) and [setup guide](../docs/GETTING_STARTED.md). From an environment with this component's requirements installed:

```bash
python -m factory.desktop
python -m factory check
python -m factory demo --minutes 0.5 --width 640 --height 360
```

Run commands from this directory. The sibling `voiceover-factory/vf` package is imported by the configuration module. Runtime data is created locally and ignored by Git. For all commands, use `python -m factory --help`.

Historical detailed implementation notes are retained in [docs/history](../docs/history/video-factory-app.md); the current root docs take precedence for status and limitations.
