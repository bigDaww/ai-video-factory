# Validation

Checked locally on Windows using Python 3.14.7 and the existing component environments on 2026-12-08. The test suites use fake external services; FFmpeg runs for real in the media integration tests. No paid generations or model downloads were part of these checks.

| Check | Result |
| --- | --- |
| Video application: planning, end-to-end render, resume, replacements, library and CapCut handoff | 9 passed |
| Voiceover factory: mock HTTP, queues, text preparation, failure handling and resume | 31 passed |
| Avatar provider: budget, caching, monitoring, model/provider logic with fake Modal | 46 passed; 2 Modal/Python deprecation warnings |
| Publication guard regression checks | 4 passed |
| Source/path publication scan | No findings in the staged release |
| Exact comparison against local credential values | No values found in publishable text |
| Offline demo | 53.6-second 640x360 fixture MP4; all 9 export QC checks passed; $0 in provider calls |

The demo requested a short target; the deterministic mock script produced a longer measured narration. The edit follows that measured duration rather than stretching speech to fit a target. Its audio is synthetic and its placeholders are labelled.

GitHub Actions targets Python 3.11 on Ubuntu with FFmpeg. That is a separate environment; its remote result must be checked after publication. The Windows checks do not imply that the remote workflow has already passed.

The checks do not certify current provider promotions, all model licences, GPU quality, production-scale throughput, macOS desktop behavior, Google Flow automation, or perceptual lip synchronization.
