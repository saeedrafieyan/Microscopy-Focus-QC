"""Microscopy-Focus-QC: center-weighted focus QC and all-in-focus fusion for Nikon ND2 chip microscopy."""

import os as _os

# PyTorch (GPU engine) and Anaconda's NumPy each ship Intel's OpenMP runtime; loading
# both aborts the process on Windows ("OMP: Error #15"). Allow the duplicate runtime.
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

#: User-facing project name. Use this in GUI text, reports, and documentation.
#: The Python package/module path remains ``chip_focus_qc`` for backward compatibility.
PROJECT_NAME = "Microscopy-Focus-QC"

#: Software version stamped into outputs (CSV, manifest, reports) for traceability.
__version__ = "0.4.4.1"

# Imported after the constants above so submodules can do ``from chip_focus_qc
# import PROJECT_NAME`` during package initialization without a circular import.
from chip_focus_qc.config import FocusQCConfig  # noqa: E402
from chip_focus_qc.pipeline import run_pipeline  # noqa: E402

__all__ = ["FocusQCConfig", "run_pipeline", "PROJECT_NAME", "__version__"]
