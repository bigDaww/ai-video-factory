# Avatar research and GPU provider

Experimental Modal execution, budget reservations, job recovery, model-specific runners, TBDub Student and LTX-2.5 tests, and SyncNet investigation helpers.

This component is separate from the portable local editor workflow. Its tests fake external inference and do not demonstrate that a container builds or that a model is synchronized. Installing dependencies does not download weights or authorize paid jobs.

See [provider boundaries](../docs/PROVIDERS.md), [third-party notices](../THIRD_PARTY_NOTICES.md) and the [historical benchmark reference](../docs/history/ai-video-factory.md).

```bash
python -m avatar_gpu --help
python -m tbdub_test --help
python -m ltx25_test --help
```

Run from this directory. Downloaded upstream repositories, cloud tokens, local ledgers and model weights are deliberately excluded. SyncNet needs separate upstream code, weights and a compatible research environment.
