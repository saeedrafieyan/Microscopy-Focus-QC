from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.fusion import FusionResult, fuse_stack
from chip_focus_qc.microscope.interfaces import MicroscopeController


@dataclass(slots=True)
class SimpleAdaptiveAcquisitionStrategy:
    min_confidence: float = 0.35
    max_planes: int = 5
    z_step: float = 1.0

    def propose_next_z_positions(
        self,
        current_focus_map: np.ndarray,
        confidence_map: np.ndarray,
        history: list[dict[str, Any]],
    ) -> list[float]:
        if not history:
            return [0.0]
        current_z = float(history[-1]["z"])
        direction = -1.0 if len(history) % 2 else 1.0
        return [current_z + direction * self.z_step * len(history)]

    def should_stop_acquisition(
        self,
        confidence_map: np.ndarray,
        unresolved_patch_fraction: float,
        history: list[dict[str, Any]],
    ) -> bool:
        return (
            float(np.mean(confidence_map)) >= self.min_confidence
            or len(history) >= self.max_planes
            or unresolved_patch_fraction <= 0.05
        )


def simulate_adaptive_acquisition(
    microscope: MicroscopeController,
    strategy: SimpleAdaptiveAcquisitionStrategy,
    config: FocusQCConfig,
) -> tuple[FusionResult, list[dict[str, Any]]]:
    """Prototype adaptive acquisition loop using a mock or real-compatible controller."""

    history: list[dict[str, Any]] = []
    captured: list[np.ndarray] = []
    confidence = np.zeros((1, 1), dtype=np.float32)
    focus_map = np.zeros((1, 1), dtype=np.float32)
    unresolved = 1.0
    while True:
        next_positions = strategy.propose_next_z_positions(focus_map, confidence, history)
        if not next_positions:
            break
        z = next_positions[0]
        frame = microscope.capture_at_z(z)
        captured.append(np.asarray(frame, dtype=np.float32))
        partial_stack = np.stack(captured, axis=0)
        result = fuse_stack(partial_stack, config)
        confidence = result.confidence_map
        focus_map = result.selected_z_fullres
        unresolved = result.unresolved_patch_fraction
        history.append({"z": z, "mean_confidence": result.mean_fusion_confidence, "unresolved": unresolved})
        if strategy.should_stop_acquisition(confidence, unresolved, history):
            return result, history
    return fuse_stack(np.stack(captured, axis=0), config), history
