"""Détection matérielle réelle (CPU/RAM/GPU/VRAM), chronométrage et nettoyage mémoire."""

from __future__ import annotations

import gc
import os
import platform
import time
from contextlib import contextmanager

import psutil


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def hardware_report() -> dict:
    """Inspecte réellement l'environnement ; ne suppose jamais la présence d'un ou deux GPU."""
    vm = psutil.virtual_memory()
    rep = {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
           "ram_total_gb": round(vm.total / 1024**3, 2), "ram_available_gb": round(vm.available / 1024**3, 2),
           "torch": None, "cuda_available": False, "gpu_count": 0, "gpus": []}
    try:
        import torch
        rep["torch"] = torch.__version__
        rep["cuda_available"] = bool(torch.cuda.is_available())
        rep["gpu_count"] = torch.cuda.device_count() if rep["cuda_available"] else 0
        for i in range(rep["gpu_count"]):
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            rep["gpus"].append({"index": i, "name": props.name, "capability": f"{props.major}.{props.minor}",
                                "vram_total_gb": round(total / 1024**3, 2), "vram_free_gb": round(free / 1024**3, 2),
                                "bf16_supported": props.major >= 8, "fp16_supported": props.major >= 6})
    except Exception as exc:  # torch absent ou CUDA inutilisable
        rep["torch_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return rep


def best_device(min_free_gb: float = 2.0) -> str:
    try:
        import torch
        if torch.cuda.is_available():
            frees = [torch.cuda.mem_get_info(i)[0] / 1024**3 for i in range(torch.cuda.device_count())]
            best = max(range(len(frees)), key=lambda i: frees[i])
            if frees[best] >= min_free_gb:
                return f"cuda:{best}"
    except Exception:
        pass
    return "cpu"


def free_gpu_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def rss_gb() -> float:
    return round(psutil.Process().memory_info().rss / 1024**3, 3)


def vram_used_gb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return round(sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 1024**3, 3)
    except Exception:
        pass
    return None


class Timer:
    """Collecte des durées et de la mémoire par étape (utilisé par le rapport de performance M15)."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    @contextmanager
    def measure(self, step: str, **extra):
        rss0, t0 = rss_gb(), time.perf_counter()
        try:
            yield
        finally:
            self.records.append({"step": step, "seconds": round(time.perf_counter() - t0, 4), "rss_gb_before": rss0,
                                 "rss_gb_after": rss_gb(), "vram_peak_gb": vram_used_gb(), **extra})


TIMER = Timer()
