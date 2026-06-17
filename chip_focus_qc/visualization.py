from __future__ import annotations

from pathlib import Path

import matplotlib

# This module only renders figures to files, never to a screen. Force the
# non-interactive Agg backend so figure generation never depends on a GUI
# toolkit (Tk/Qt) being available in the runtime environment.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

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


def save_contact_sheet(
    panels: list[tuple[str, np.ndarray, str]],
    output_path: Path,
    title: str,
) -> None:
    """Save a validation contact sheet from (label, image, cmap) panels.

    Used to put the best-z reference, fused image, z-map, and confidence map
    side by side for quick visual QC.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(panels)
    cols = min(4, n) if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (label, image, cmap) in zip(axes, panels):
        arr = np.asarray(image, dtype=np.float32)
        if cmap == "gray":
            arr = robust_normalize(arr, p_low=1.0, p_high=99.0)
            ax.imshow(arr, cmap="gray", vmin=0.0, vmax=1.0)
        else:
            finite_max = float(np.nanmax(arr)) if arr.size else 1.0
            vmax = finite_max if finite_max > 0 else 1.0
            im = ax.imshow(arr, cmap=cmap, vmin=float(np.nanmin(arr)) if arr.size else 0.0, vmax=vmax)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def save_binary_mask_png(mask: np.ndarray, output_path: Path) -> None:
    """Save a boolean/region mask as a compact PNG (white = inside mask)."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = (np.asarray(mask).astype(np.float32) > 0.5).astype(np.uint8) * 255
    Image.fromarray(arr).save(output_path)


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
