"""Standalone LTX-2.5 22B distilled (int8) avatar benchmark on a Modal L40S, using the community template
https://github.com/tenitsky/ltx-2.5-template-files unchanged (pinned commit): its long-form FLF2V workflow,
comfyui-ltx-longform nodes, model files, audio conditioning and stitching. Run from ai-video-factory/:

    python -m ltx25_test plan                                   # settings and worst-case costs, no network
    python -m ltx25_test download --approve-spend               # CPU only, ~45 GB into avatar-weights-ltx25
    python -m ltx25_test export-workflow --approve-spend        # CPU only, template workflow -> API format
    python -m ltx25_test run --image host.png --audio voice.mp3 --seconds 9 --approve-spend
    python -m ltx25_test resume                                 # after a crash, power cut or --no-wait
    python -m ltx25_test status | cancel --job-id <id>

Spending goes through data/budget_ledger.json, group "ltx25" (cap $1.50). Outputs: data/clips, data/benchmarks.
"""
