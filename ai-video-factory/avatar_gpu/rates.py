"""Cost model. All figures are ESTIMATES: Modal's invoice is the source of truth.

GPU, CPU and memory rates below come from a third-party summary of https://modal.com/pricing
(itechguides.com, checked 2026-11-27). The official page did not expose the per-GPU table in the
text we could fetch, so verify the numbers on your own Modal pricing page and, if they differ,
put the real values in data/rates.json (same keys) and they will override these.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

GPU_USD_PER_SEC: dict[str, float] = {
    "T4": 0.000164,
    "L4": 0.000222,
    "A10": 0.000306,
    "L40S": 0.000542,
    "A100-40GB": 0.000583,
    "A100-80GB": 0.000694,
    "RTX-PRO-6000": 0.000842,
    "H100": 0.001097,
    "H200": 0.001261,
    "B200": 0.001736,
}
CPU_USD_PER_CORE_SEC = 0.0000131  # per physical core
MEM_USD_PER_GIB_SEC = 0.00000222
RATES_SOURCE = "third-party summary of modal.com/pricing, 2026-11-27 (unverified against your account)"


@dataclass(frozen=True)
class Rates:
    gpu: dict[str, float]
    cpu_core: float = CPU_USD_PER_CORE_SEC
    mem_gib: float = MEM_USD_PER_GIB_SEC
    source: str = RATES_SOURCE


def load_rates(data_dir: Path | None = None) -> Rates:
    gpu = dict(GPU_USD_PER_SEC)
    cpu, mem, src = CPU_USD_PER_CORE_SEC, MEM_USD_PER_GIB_SEC, RATES_SOURCE
    if data_dir:
        p = Path(data_dir) / "rates.json"
        if p.exists():
            o = json.loads(p.read_text())
            gpu.update(o.get("gpu", {}))
            cpu = o.get("cpu_core", cpu)
            mem = o.get("mem_gib", mem)
            src = o.get("source", "user-supplied data/rates.json")
    return Rates(gpu, cpu, mem, src)


def gpu_key(gpu: str) -> str:
    """'L4' -> 'L4'; 'A100-80GB:1' -> 'A100-80GB'. Modal GPU strings may carry a count."""
    return gpu.split(":")[0].upper().replace("A100-80GB", "A100-80GB")


def cost_usd(rates: Rates, gpu: str, seconds: float, cpu_cores: float, mem_mib: int) -> dict:
    key = gpu_key(gpu)
    if key not in rates.gpu:
        raise KeyError(f"No rate for GPU '{gpu}'. Add it to data/rates.json (gpu: {{'{key}': usd_per_sec}}).")
    g = rates.gpu[key] * seconds
    c = rates.cpu_core * cpu_cores * seconds
    m = rates.mem_gib * (mem_mib / 1024.0) * seconds
    return {"gpu_usd": g, "cpu_usd": c, "mem_usd": m, "total_usd": g + c + m, "seconds": seconds}
