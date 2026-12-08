# Production case study: an editable long-form episode

The project evolved from low-cost talking-head experiments into a local production workbench. The practical goal was a roughly twelve-minute narrated episode with limited presenter screen time and editable visual coverage.

## What changed through production

Early avatar experiments showed that realistic appearance and synchronized speech are separate problems. FlashHead Lite and MuseTalk trials were unsatisfactory for the intended presenter. TBDub Student and LTX trials looked more realistic, while audio alignment and local drift still required investigation. The code preserves the experiments rather than presenting one model as a universally solved avatar pipeline.

The visual workflow also changed. Editing generated HTML for every small timeline adjustment was awkward for the creator. A CapCut handoff with image motion baked into ordinary MP4s provided a more familiar editing surface.

## A completed assembly

A recent episode had a saved narration duration of **738.7 seconds**. Its background edit used **25 new still images** and **37 library-video placements**. At 30 fps, images occupied 11,081 frames and library video 11,080 frames: approximately 50:50 by background screen time. This ratio is measured before presenter overlays.

The creator then requested **60 seconds of presenter footage**, all in the first seven minutes. Four excerpts were taken from the existing narration, concatenated and submitted with the selected presenter using HeyGen Avatar III. The returned audio was compared with the source separately for each passage. A consistent **23 ms audio offset** was accounted for during cutting; waveform correlation was approximately 0.997. This validates the audio correspondence, not perceptual lip-sync quality or a SyncNet score.

The resulting four muted, normal-speed clips were placed above the saved background edit. Narration remained the master audio. The last presenter overlay ended at 335.7 seconds. The assembled native CapCut timeline was opened and previewed. These measurements describe one run, not a throughput or quality guarantee.

## Which parts are source code and which were assisted operations?

| Work | Public implementation |
| --- | --- |
| Profiles, queue, stage caching, image slots, library matching, captions, render and import folder | Included Python application |
| Budget ledger, GPU providers and research runners | Included experimental source; weights excluded |
| Google Flow image generation | Assistant-operated external service; no general Flow automation API shipped |
| HeyGen Avatar III selection and submission for the case study | Authorized external connector operation; no account session or private asset IDs shipped |
| Frame cuts, per-passage audio comparison and native CapCut placement | Project-specific production helpers used during the assisted edit; not advertised as the portable app's import-folder feature |
| Final creative judgment and publication | Human review |

## What this demonstrates

The engineering contribution is coordinating asynchronous, partly manual media work without losing state: separating inexpensive preparation from paid execution, making cache identity explicit, maintaining a single narration timeline, and delivering media that can be edited outside the application.

Production recordings, host likenesses, cloned-voice IDs, account usage records and channel-specific instructions remain private. The downloadable demo is synthetic fixture output so reviewers can exercise the local pipeline without those materials.
