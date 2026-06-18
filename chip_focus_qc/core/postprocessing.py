"""Optional post-processing of the fused/recommended image.

Post-processed images are DERIVED visualization / segmentation-preprocessing
outputs. They must not be treated as raw quantitative intensity data unless
assay-specific validation is performed. Original and intermediate scientific
outputs are never overwritten — post-processing writes to its own folder only.

Classical post-processing is implemented now (numpy-only, conservative). Deep
models (Noise2Void, CARE, deconvolution) are plugin interfaces only and stay
disabled unless an external, validated configuration is provided.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from chip_focus_qc.core.masks import box_mean
from chip_focus_qc.core.preprocessing import _gaussian_blur_separable

WARNING = (
    "Post-processed output is a derived visualization/segmentation-preprocessing image; "
    "it is NOT raw quantitative intensity data unless assay-specific validation is performed."
)


@dataclass(slots=True)
class PostprocessResult:
    image: np.ndarray | None
    method: str
    enabled: bool
    parameters: dict = field(default_factory=dict)
    warning: str = ""

    def as_dict(self) -> dict:
        return {
            "postprocessing_enabled": self.enabled,
            "postprocess_method": self.method,
            "postprocess_parameters": self.parameters,
            "postprocess_warning": self.warning,
        }


def _unsharp(image: np.ndarray, amount: float, blur_strength: float) -> np.ndarray:
    blurred = _gaussian_blur_separable(image, max(blur_strength, 0.3))
    return np.clip(image + amount * (image - blurred), 0.0, 1.0).astype(np.float32)


def _local_contrast_preview(image: np.ndarray, radius: int = 16) -> np.ndarray:
    """Weber-style local contrast normalization for PREVIEW/segmentation only."""

    local_mean = box_mean(image, radius)
    out = (image - local_mean) / (local_mean + 0.05) + 0.5
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def classical_postprocess(image: np.ndarray, config) -> PostprocessResult:
    """Conservative classical enhancement: mild denoise + gentle unsharp (+optional CLAHE-like preview)."""

    img = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    params: dict = {}
    out = img
    if config.postprocess_denoise_strength > 0.0:
        out = _gaussian_blur_separable(out, min(config.postprocess_denoise_strength, 0.5))
        params["denoise_strength"] = float(config.postprocess_denoise_strength)
    out = _unsharp(out, config.postprocess_unsharp_amount, 0.4)
    params["unsharp_amount"] = float(config.postprocess_unsharp_amount)
    if config.postprocess_clahe_for_preview:
        out = _local_contrast_preview(out)
        params["local_contrast_preview"] = True
    return PostprocessResult(
        image=out.astype(np.float32), method="classical", enabled=True,
        parameters=params, warning=WARNING,
    )


def _plugin_unavailable(method: str, dependency: str) -> PostprocessResult:
    return PostprocessResult(
        image=None, method=method, enabled=False,
        parameters={"dependency": dependency},
        warning=(
            f"{method} is a plugin interface only and is not configured. It requires a "
            f"validated {dependency} model/config for this chip assay. No output written."
        ),
    )


def postprocess(image: np.ndarray, config) -> PostprocessResult:
    """Dispatch to the requested post-processing method (default: none)."""

    method = config.postprocess_method
    if not config.enable_postprocessing or method == "none":
        return PostprocessResult(image=None, method="none", enabled=False, warning="")
    if method == "classical":
        return classical_postprocess(image, config)
    if method == "n2v_plugin":
        return _plugin_unavailable("n2v_plugin", "Noise2Void")
    if method == "care_plugin":
        return _plugin_unavailable("care_plugin", "CARE")
    if method == "deconvolution_plugin":
        return _plugin_unavailable("deconvolution_plugin", "PSF/deconvolution")
    return PostprocessResult(image=None, method=method, enabled=False,
                             warning=f"Unknown postprocess method: {method}")
