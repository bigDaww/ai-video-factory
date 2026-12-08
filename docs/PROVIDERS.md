# Providers and experiment boundaries

| Area | Included integration | Requirements / limitations |
| --- | --- | --- |
| Script | OpenAI-compatible HTTP endpoint, Kiro CLI, manual import, mock | Supply your own available model, credentials and provider entitlement |
| Narration | Legacy HeyGen free-model adapter, existing audio, mock | Adapter enforces a historical promotion deadline; existing audio is the default portable recommendation |
| Images | OpenAI-compatible image generation, user files, placeholders | Own credentials and image budget when generating; Google Flow work in the case study was externally assisted |
| Editor | CapCut import bundle, HyperFrames composition, FFmpeg | CapCut is installed separately; native draft compatibility is not a stable application API |
| Avatar research | Modal + FlashHead, InfiniteTalk, MuseTalk, TBDub Student, LTX-2.5 | Explicit spend approval, own weights/accounts, model-specific licence restrictions and infrastructure setup |
| Sync evaluation | SyncNet helper scripts | External SyncNet source/weights and compatible Python dependencies must be installed separately |

The application does not ship ElevenLabs narration support. The HeyGen Avatar III render in the case study was made through an authorized external connector, not the legacy narration adapter.

No installation, test or offline demo launches GPU inference. Historical timeout/rate tables are engineering estimates, not current bills. Reservations are not final charges; reconcile them against real cloud usage.

The base test environment is intentionally separate from experimental GPU/SyncNet environments. Do not install CUDA research requirements over the working desktop environment. Some tests fake Modal completely and therefore cannot validate container builds, model downloads or GPU results.

Downloaded model repositories and weights are excluded. Pinned upstream revisions and download logic remain in the research source. Review each upstream project's terms before using its models or redistributing derived assets. Links and attribution are listed in [third-party notices](../THIRD_PARTY_NOTICES.md).
