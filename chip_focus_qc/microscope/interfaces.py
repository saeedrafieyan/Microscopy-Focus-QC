from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class CameraController(Protocol):
    def capture_frame(self, channel: int | str | None = None) -> np.ndarray:
        """Capture one image frame from the active camera."""

    def get_metadata(self) -> dict[str, Any]:
        """Return current camera metadata."""


class ZStageController(Protocol):
    def get_z_position(self) -> float:
        """Return current z-stage position."""

    def move_to_z(self, z: float) -> None:
        """Move to an absolute z position."""

    def move_relative_z(self, delta: float) -> None:
        """Move relative to the current z position."""


class MicroscopeController(Protocol):
    def capture_at_z(self, z: float, channel: int | str | None = None) -> np.ndarray:
        """Move to z and capture one image."""

    def get_current_position(self) -> dict[str, Any]:
        """Return current microscope position metadata."""


class AcquisitionStrategy(Protocol):
    def propose_next_z_positions(
        self,
        current_focus_map: np.ndarray,
        confidence_map: np.ndarray,
        history: list[dict[str, Any]],
    ) -> list[float]:
        """Suggest additional z positions to capture."""

    def should_stop_acquisition(
        self,
        confidence_map: np.ndarray,
        unresolved_patch_fraction: float,
        history: list[dict[str, Any]],
    ) -> bool:
        """Return True when enough focus confidence has been reached."""
