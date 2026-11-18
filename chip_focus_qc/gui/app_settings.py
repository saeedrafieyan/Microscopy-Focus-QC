"""Persistent app settings (single shared dataset + output roots).

Stored in the user's home as JSON so the app always opens the same dataset on a
drive instead of a different folder per project.
"""

from __future__ import annotations

import json
from pathlib import Path

SETTINGS_PATH = Path.home() / ".microscopy_focus_qc.json"
DEFAULTS = {"dataset_root": "", "output_root": "", "results_root": "", "detail": "standard", "analysis": ""}


def load_settings() -> dict:
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        return {**DEFAULTS, **{k: data.get(k, v) for k, v in DEFAULTS.items()}}
    except Exception:
        return dict(DEFAULTS)


def save_settings(settings: dict) -> None:
    try:
        current = load_settings()
        current.update({k: str(v) for k, v in settings.items() if k in DEFAULTS})
        SETTINGS_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")
    except Exception:
        pass


def default_output_for(dataset_root: str | Path) -> Path:
    """Default output root that lives alongside the dataset for easy management."""

    return Path(dataset_root) / "_focus_qc_outputs"
