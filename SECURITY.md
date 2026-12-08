# Security and private data

Keep API keys in local environment variables or ignored `.env` files. Example files must contain empty credential values. The repository excludes production channels, databases, voice-clone IDs, media libraries, generated projects, job ledgers, signed media URLs, model weights and installed dependencies.

Run `python tools/check_publication.py` before committing. It checks tracked paths when Git is initialized, plus known credential patterns and example-file assignments. It is a guardrail, not a guarantee that every possible secret or private detail can be detected.

If you discover a credential in a public commit, revoke it with its provider and remove it from history. Do not put the value into a public issue. Report ordinary reproducible defects through an issue with synthetic data and redacted logs.

The pipeline may invoke installed command-line applications and configured external providers. Use your own accounts and media permissions. Provider cost caps do not replace cloud billing controls.
