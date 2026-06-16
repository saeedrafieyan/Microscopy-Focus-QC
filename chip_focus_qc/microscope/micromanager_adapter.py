from __future__ import annotations


class MicroManagerAdapter:
    """Stub adapter for future Micro-Manager integration.

    This class intentionally has no hard dependency on pycromanager or
    Micro-Manager. Production microscope control should be added behind this
    boundary once hardware and acquisition safety requirements are defined.
    """

    def __init__(self) -> None:
        raise RuntimeError(
            "MicroManagerAdapter is a stub. Install and validate a hardware-specific "
            "adapter before using real microscope control."
        )
