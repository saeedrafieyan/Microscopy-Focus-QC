from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class MockMicroscopeController:
    """Simulate microscope acquisition from an existing z-stack."""

    stack: np.ndarray
    z_positions: list[float] | None = None
    current_z: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.z_positions is None:
            self.z_positions = [float(i) for i in range(self.stack.shape[0])]
        self.current_z = self.z_positions[0]

    def capture_frame(self, channel: int | str | None = None) -> np.ndarray:
        return self.capture_at_z(self.current_z, channel=channel)

    def get_metadata(self) -> dict[str, Any]:
        return {"z_position": self.current_z, **self.metadata}

    def get_z_position(self) -> float:
        return self.current_z

    def move_to_z(self, z: float) -> None:
        self.current_z = float(z)

    def move_relative_z(self, delta: float) -> None:
        self.current_z += float(delta)

    def capture_at_z(self, z: float, channel: int | str | None = None) -> np.ndarray:
        self.move_to_z(z)
        assert self.z_positions is not None
        idx = min(range(len(self.z_positions)), key=lambda i: abs(self.z_positions[i] - z))
        return np.asarray(self.stack[idx])

    def get_current_position(self) -> dict[str, Any]:
        return {"z": self.current_z}
