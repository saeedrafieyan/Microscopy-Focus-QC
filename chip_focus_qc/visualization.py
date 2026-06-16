from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from chip_focus_qc.metrics import robust_normalize


def save_preview_png(image: np.ndarray, output_path: Path, percentiles: tuple[float, float]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = robust_normalize(image, p_low=percentiles[0], p_high=percentiles[1])
    Image.fromarray((arr * 255).astype(np.uint8)).save(output_path)


def save_heatmap_png(
    heatmap: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    im = ax.imshow(heatmap, cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.set_xlabel("patch x")
    ax.set_ylabel("patch y")
    fig.colorbar(im, ax=ax, label="combined focus score")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_mask_png(mask: np.ndarray, output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    im = ax.imshow(mask.astype(float), cmap="gray_r", vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.set_xlabel("patch x")
    ax.set_ylabel("patch y")
    fig.colorbar(im, ax=ax, label="mask")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
