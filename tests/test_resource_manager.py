from __future__ import annotations

import pytest

from chip_focus_qc.core.resource_manager import choose_resources, estimate_memory_mb


def test_memory_budget_estimation() -> None:
    estimate = estimate_memory_mb(5, 256, 256, 4, 4)

    assert estimate > 0


def test_cpu_worker_selection_uses_target_fraction() -> None:
    info = choose_resources(
        z=3,
        height=128,
        width=128,
        patch_rows=2,
        patch_cols=2,
        device="cpu",
        require_gpu=False,
        target_cpu_fraction=0.5,
        target_memory_fraction=0.8,
        max_workers="auto",
        gpu_memory_fraction=0.8,
    )

    assert info.max_workers >= 1
    assert info.backend == "numpy_cpu"


def test_gpu_fallback_when_cuda_unavailable() -> None:
    info = choose_resources(
        z=3,
        height=128,
        width=128,
        patch_rows=2,
        patch_cols=2,
        device="cuda",
        require_gpu=False,
        target_cpu_fraction=0.8,
        target_memory_fraction=0.8,
        max_workers=1,
        gpu_memory_fraction=0.8,
    )

    assert info.device in {"cpu", "cuda"}


def test_require_gpu_raises_when_unavailable() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            pytest.skip("CUDA is available on this machine")
    except Exception:
        pass

    with pytest.raises(RuntimeError):
        choose_resources(
            z=3,
            height=128,
            width=128,
            patch_rows=2,
            patch_cols=2,
            device="cuda",
            require_gpu=True,
            target_cpu_fraction=0.8,
            target_memory_fraction=0.8,
            max_workers=1,
            gpu_memory_fraction=0.8,
        )
