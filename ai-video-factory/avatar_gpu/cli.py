from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .budget import BudgetExceeded, BudgetLedger
from .modal_provider import ModalAvatarProvider, default_data_dir
from .registry import MODELS


def _data(args) -> Path:
    return Path(args.data_dir) if getattr(args, "data_dir", None) else default_data_dir()


def cmd_plan(args) -> int:
    from .bench import plan
    print(json.dumps(plan(args.model, _data(args), args.gpu, args.resolution), indent=2))
    return 0


def cmd_check(args) -> int:
    ok = True
    for key in (args.model,) if args.model else MODELS:
        a = ModalAvatarProvider(key, data_dir=_data(args)).check_availability()
        print(f"{key:<22} {'READY' if a.available else 'NOT READY'}: {a.reason}")
        ok &= a.available
    return 0 if ok else 1


def cmd_weights(args) -> int:
    import modal
    from . import modal_app
    data = _data(args)
    p = ModalAvatarProvider(args.model, data_dir=data)
    spec = p.spec
    if args.action == "status":
        print("weights ready:", p.weights_ready())
        return 0
    # CPU-only download function; cost is CPU+memory only, but it is still reserved against the budget
    fn_cpu, fn_mem, fn_timeout = {"lite": (2, 4096, 3600), "pro": (2, 4096, 3600),
                                  "musetalk": (modal_app.MT_DL_CPU, modal_app.MT_DL_MEM_MIB, modal_app.MT_DL_TIMEOUT_S)
                                  }.get(spec.weights_key, (4, 8192, 7200))
    from .rates import cost_usd
    worst = fn_timeout * (fn_cpu * p.rates.cpu_core + (fn_mem / 1024) * p.rates.mem_gib)
    print(f"Download {spec.weights_key} weights into volume '{spec.weights_volume}' "
          f"(CPU container, no GPU). Worst-case compute ${worst:.3f}. "
          f"Note: Modal volume storage may be billed separately; delete the volume when finished benchmarking.")
    if not args.approve_spend:
        print("Dry run. Re-run with --approve-spend.")
        return 0
    from .registry import PAUSED
    if args.model in PAUSED:
        print(f"REFUSED: {args.model} is paused ({PAUSED[args.model]}).")
        return 2
    ledger = BudgetLedger(data / "budget_ledger.json")
    lid = ledger.reserve(spec.budget_group, f"weights:{spec.weights_key}", worst)
    t0 = time.time()
    try:
        with modal.enable_output(), modal_app.app.run():
            if spec.weights_key in ("lite", "pro"):
                info = modal_app.download_flashhead.remote(spec.weights_key)
            elif spec.weights_key == "musetalk":
                info = modal_app.download_musetalk.remote()
            else:
                info = modal_app.download_infinitetalk.remote()
    except Exception:
        ledger.finish(lid, min(worst, (time.time() - t0) * (fn_cpu * p.rates.cpu_core + (fn_mem / 1024) * p.rates.mem_gib)),
                      "settled", {"outcome": "failed"})
        raise
    secs = time.time() - t0
    ledger.finish(lid, secs * (fn_cpu * p.rates.cpu_core + (fn_mem / 1024) * p.rates.mem_gib), "finished",
                  {"seconds": secs})
    print(json.dumps(info, indent=2))
    return 0


def cmd_bench(args) -> int:
    from .bench import run_benchmark
    try:
        if not (args.image or args.video or args.host_library):
            print("Error: give --image, --video or --host-library")
            return 2
        res = run_benchmark(args.model, Path(args.image) if args.image else None, Path(args.audio),
                            seconds=args.seconds, seed=args.seed,
                            prompt=args.prompt, gpu=args.gpu, data_dir=_data(args), approve_spend=args.approve_spend,
                            force=args.force, allow_short=args.allow_short,
                            video=Path(args.video) if args.video else None, resolution=args.resolution,
                            anchor=args.crop_anchor,
                            host_library=Path(args.host_library) if args.host_library else None)
    except BudgetExceeded as e:
        print(f"REFUSED: {e}")
        return 2
    return 0 if res.get("status") in ("ok", "dry_run") else 1


def cmd_resume(args) -> int:
    """Reconnect to an already-submitted job and collect it. Never submits new work, so needs no --approve-spend."""
    from .bench import resume_job
    res = resume_job(args.job_id, data_dir=_data(args))
    return 0 if res.get("status") in ("ok", "nothing_to_resume") else 1


def cmd_recover(args) -> int:
    from .bench import recover_job
    res = recover_job(args.job_id, data_dir=_data(args), approve_spend=args.approve_spend)
    return 0 if res.get("status") in ("ok", "dry_run") else 1


def cmd_jobs(args) -> int:
    from .jobs import JobStore
    data = _data(args)
    led = BudgetLedger(data / "budget_ledger.json")
    for r in JobStore(data).all():
        e = led.entry(r.get("ledger_id", "")) or {}
        print(f"{r['job_id']}  {r.get('model'):<16} {r.get('gpu', ''):<5} state={r.get('state', '?'):<10} "
              f"ledger={e.get('status', '?'):<9} submitted={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(r['submitted_at']))}")
    return 0


def cmd_ledger(args) -> int:
    led = BudgetLedger(_data(args) / "budget_ledger.json")
    if args.action == "settle":
        led.settle(args.job_id, args.actual)
        print("settled")
    else:
        s = led.summary()
        for g, v in s.items():
            if g != "entries":
                print(f"{g:<18} cap ${v['cap']:.2f}  used/reserved ${v['spent_or_reserved']:.4f}  remaining ${v['remaining']:.4f}")
        for e in s["entries"]:
            print(f"  {e['id']}  {e['group']:<17} {e['status']:<9} reserved ${e['reserved_usd']:.4f} "
                  f"actual {('$%.4f' % e['actual_usd']) if e['actual_usd'] is not None else '-':<9} {e['label']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="avatar_gpu", description="Modal GPU avatar benchmarks and provider")
    p.add_argument("--data-dir")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("plan", help="show cost/budget plan; no network, no spend")
    sp.add_argument("model", choices=sorted(MODELS))
    sp.add_argument("--gpu")
    sp.add_argument("--resolution", choices=["480", "720"], help="InfiniteTalk only")
    sp.set_defaults(fn=cmd_plan)

    sp = sub.add_parser("check", help="verify Modal credentials and cached weights (free API calls)")
    sp.add_argument("model", nargs="?", choices=sorted(MODELS))
    sp.set_defaults(fn=cmd_check)

    sp = sub.add_parser("weights", help="download model weights into a Modal Volume (CPU only)")
    sp.add_argument("action", choices=["download", "status"])
    sp.add_argument("model", choices=sorted(MODELS))
    sp.add_argument("--approve-spend", action="store_true")
    sp.set_defaults(fn=cmd_weights)

    sp = sub.add_parser("bench", help="run ONE benchmark job on a GPU")
    sp.add_argument("model", choices=sorted(MODELS))
    sp.add_argument("--image", help="host reference image (png/jpg)")
    sp.add_argument("--video", help="InfiniteTalk: 16:9 reference video of the host (video-to-video)")
    sp.add_argument("--host-library", help="InfiniteTalk: folder of a channel's 16:9 host clips; one is picked automatically")
    sp.add_argument("--resolution", choices=["480", "720"],
                    help="InfiniteTalk output: 480 = 896x448, 720 = 1280x704 (default 480)")
    sp.add_argument("--crop-anchor", choices=["center", "top"], default="center",
                    help="which part of a 16:9 frame to keep when it is cropped to the model's size")
    sp.add_argument("--audio", required=True, help="voiceover (wav/mp3)")
    sp.add_argument("--seconds", type=float, default=10.0)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--prompt", help="InfiniteTalk only")
    sp.add_argument("--gpu", help="override the model's default GPU (for example L40S)")
    sp.add_argument("--approve-spend", action="store_true", help="required to start a paid GPU job")
    sp.add_argument("--force", action="store_true", help="repeat even if an identical run is recorded")
    sp.add_argument("--allow-short", action="store_true")
    sp.set_defaults(fn=cmd_bench)

    sp = sub.add_parser("resume", help="reconnect to a submitted job and collect its result (no new spend)")
    sp.add_argument("--job-id", help="Modal FunctionCall id (default: newest unfinished job)")
    sp.set_defaults(fn=cmd_resume)

    sp = sub.add_parser("recover", help="collect a finished GPU call whose result failed to load locally (CPU only)")
    sp.add_argument("--job-id", required=True)
    sp.add_argument("--approve-spend", action="store_true")
    sp.set_defaults(fn=cmd_recover)

    sp = sub.add_parser("jobs", help="list submitted jobs and their ledger state")
    sp.set_defaults(fn=cmd_jobs)

    sp = sub.add_parser("ledger", help="show or settle the spending ledger")
    sp.add_argument("action", choices=["show", "settle"], nargs="?", default="show")
    sp.add_argument("--job-id")
    sp.add_argument("--actual", type=float)
    sp.set_defaults(fn=cmd_ledger)

    args = p.parse_args(argv)
    try:  # show progress immediately even when output is redirected to a file
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    try:
        return args.fn(args)
    except (BudgetExceeded, KeyError, ValueError) as e:
        print(f"Error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
