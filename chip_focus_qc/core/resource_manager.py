from __future__ import annotations

import logging
import math
import os
from dataclasses import asdict, dataclass
from typing import Any

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ResourceInfo:
    cpu_count: int
    max_workers: int
    available_memory_mb: float
    memory_budget_mb: float
    estimated_memory_mb: float
    chunked: bool
    backend: str
    device: str
    gpu_available: bool
    gpu_info: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _available_memory_mb() -> float:
    try:
        import psutil

        return float(psutil.virtual_memory().available / 1024**2)
    except Exception:
        return 2048.0


def _gpu_info() -> tuple[bool, dict[str, Any]]:
    info: dict[str, Any] = {}
    try:
        import torch

        available = bool(torch.cuda.is_available())
        info["torch_cuda_available"] = available
        if available:
            index = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(index)
            info["name"] = props.name
            info["total_memory_mb"] = float(props.total_memory / 1024**2)
        return available, info
    except Exception:
        info["torch_cuda_available"] = False
    try:
        import cupy

        free, total = cupy.cuda.runtime.memGetInfo()
        info["cupy_cuda_available"] = True
        info["free_memory_mb"] = float(free / 1024**2)
        info["total_memory_mb"] = float(total / 1024**2)
        return True, info
    except Exception:
        info["cupy_cuda_available"] = False
    return False, info


def estimate_memory_mb(z: int, height: int, width: int, patch_rows: int, patch_cols: int) -> float:
    image_pixels = z * height * width
    float_arrays = image_pixels * 2 + height * width * 5
    score_arrays = z * patch_rows * patch_cols * 3
    return float((float_arrays + score_arrays) * 4 / 1024**2)


def choose_resources(
    *,
    z: int,
    height: int,
    width: int,
    patch_rows: int,
    patch_cols: int,
    device: str,
    require_gpu: bool,
    target_cpu_fraction: float,
    target_memory_fraction: float,
    max_workers: int | str,
    gpu_memory_fraction: float,
) -> ResourceInfo:
    cpu_count = os.cpu_count() or 1
    if max_workers == "auto":
        workers = max(1, math.floor(cpu_count * target_cpu_fraction))
    else:
        workers = max(1, int(max_workers))
    available_memory_mb = _available_memory_mb()
    memory_budget_mb = available_memory_mb * target_memory_fraction
    estimated_memory = estimate_memory_mb(z, height, width, patch_rows, patch_cols)
    gpu_available, gpu = _gpu_info()

    selected_device = device
    backend = "numpy_cpu"
    if device == "auto":
        selected_device = "cpu"
    if selected_device == "cuda":
        if gpu_available:
            if require_gpu:
                raise RuntimeError(
                    "CUDA was required, but no Phase 1.5 fusion algorithm currently "
                    "executes on a supported CUDA backend."
                )
            LOGGER.warning(
                "CUDA is visible, but current Phase 1.5 algorithms use the CPU backend; "
                "recording GPU availability for future acceleration."
            )
            selected_device = "cpu"
            backend = "numpy_cpu"
            memory_budget_mb = min(
                memory_budget_mb,
                float(gpu.get("free_memory_mb", gpu.get("total_memory_mb", memory_budget_mb)))
                * gpu_memory_fraction,
            )
        elif require_gpu:
            raise RuntimeError("CUDA was required but no supported CUDA backend is available.")
        else:
            LOGGER.warning("CUDA requested but unavailable; falling back to CPU.")
            selected_device = "cpu"
            backend = "numpy_cpu"

    return ResourceInfo(
        cpu_count=cpu_count,
        max_workers=workers,
        available_memory_mb=available_memory_mb,
        memory_budget_mb=memory_budget_mb,
        estimated_memory_mb=estimated_memory,
        chunked=estimated_memory > memory_budget_mb,
        backend=backend,
        device=selected_device,
        gpu_available=gpu_available,
        gpu_info=gpu,
    )
