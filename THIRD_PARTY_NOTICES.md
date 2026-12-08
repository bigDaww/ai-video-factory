# Third-party code, models and services

This repository is an orchestration and production application. It does not claim authorship of the model architectures, third-party tools, upstream weights or external editing/generation services it integrates.

| Integration | Upstream |
| --- | --- |
| SoulX-FlashHead | https://github.com/Soul-AILab/SoulX-FlashHead |
| InfiniteTalk | https://github.com/MeiGen-AI/InfiniteTalk |
| Community InfiniteTalk deployment reference | https://github.com/Square-Zero-Labs/modal-infinitetalk |
| MuseTalk | https://github.com/TMElyralab/MuseTalk |
| TBDub | https://github.com/TaoLiveAIGC/TBDub |
| LTX-2.5 community template | https://github.com/tenitsky/ltx-2.5-template-files |
| QuokkaiLab audio-conditioning workflow | https://github.com/sducly/quokkai-lab-ltx25-lipsync-fix |
| ComfyUI | https://github.com/comfyanonymous/ComfyUI |
| SyncNet | https://github.com/joonson/syncnet_python |
| FFmpeg | https://ffmpeg.org/ |

Upstream revisions are recorded where used in the source. Downloaded repositories and model weights are not redistributed. The LTX runner refers to a community template at runtime; its source, model and dependency terms remain separate from this application. HeyGen, Modal, Kiro, Google Flow, HyperFrames and CapCut are independent products, not projects authored here.

`ai-video-factory/ltx25_test/quokka.py` attributes the QuokkaiLab workflow and audio-conditioning implementation it adapts. Its upstream MIT notice is retained below, verified from the upstream LICENSE on 2026-12-08. This notice applies to that attributed upstream material, not as a blanket licence for this portfolio repository.

## QuokkaiLab upstream notice

MIT License

Copyright (c) 2026 SD_AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Python dependencies retain their own licences; installing a dependency does not transfer its authorship to this project. Voice and likeness permissions, generated-media rights and service account terms are the operator's responsibility.
