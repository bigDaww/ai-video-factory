# Voiceover Factory

Channel-specific script generation, manual script import, a batch queue, duplicate detection, segmented narration and resumable local state. Script adapters support OpenAI-compatible endpoints, a separately installed Kiro CLI, manual input and mock providers.

The narration adapter preserves a historical HeyGen free-model restriction and promotion deadline. It does not silently switch to a paid model. Current portable production can use existing narration through the video application instead.

See the [setup guide](../docs/GETTING_STARTED.md), [provider notes](../docs/PROVIDERS.md) and [historical command reference](../docs/history/voiceover-factory.md).

```bash
python -m vf --help
streamlit run app.py
```

Run from this directory after installing its requirements. Copy `.env.example` locally only when configuring real providers; keep all keys out of Git.
