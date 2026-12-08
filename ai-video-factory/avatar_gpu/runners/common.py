"""Helpers that run inside the GPU container. Heavy imports are done lazily."""
from __future__ import annotations

import subprocess
import threading
import time


class VramSampler:
    """Polls nvidia-smi so we also see memory that PyTorch's allocator statistics miss."""

    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.peak_mib: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _read(self) -> float | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
            return float(out[0]) if out else None
        except Exception:
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            v = self._read()
            if v is not None and (self.peak_mib is None or v > self.peak_mib):
                self.peak_mib = v
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> float | None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        v = self._read()
        if v is not None and (self.peak_mib is None or v > self.peak_mib):
            self.peak_mib = v
        return self.peak_mib


def environment_info() -> dict:
    import torch
    # str(): torch.__version__ is a TorchVersion object; returning it would make the result need torch to unpickle.
    info = {"torch": str(torch.__version__), "cuda": str(torch.version.cuda),
            "python": __import__("sys").version.split()[0]}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update({"gpu_name": p.name, "gpu_total_gb": round(p.total_memory / 1024**3, 2),
                     "compute_capability": f"{p.major}.{p.minor}"})
    try:
        info["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                        capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        pass
    return info


def torch_peaks() -> dict:
    import torch
    return {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 3)}


def now() -> float:
    return time.time()
