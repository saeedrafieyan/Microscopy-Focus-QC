"""Persistent app settings (single shared dataset + output roots).

Stored in the user's home as JSON so the app always opens the same dataset on a
drive instead of a different folder per project.
"""

from __future__ import annotations

import json
from pathlib import Path

SETTINGS_PATH = Path.home() / ".microscopy_focus_qc.json"
#: Bumped when a default changes, so old saved values are updated once
#: (2: "maximum" detail; 3: chips are no longer split unless "These are chips" is ticked).
SETTINGS_VERSION = "3"
DEFAULTS = {"dataset_root": "", "output_root": "", "results_root": "", "detail": "maximum", "analysis": "",
            "fluorescence": "max", "plain_pictures": "False", "settings_version": SETTINGS_VERSION}


def load_settings() -> dict:
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        out = {**DEFAULTS, **{k: data.get(k, v) for k, v in DEFAULTS.items()}}
        version = str(data.get("settings_version", ""))
        if version != SETTINGS_VERSION:
            if version not in ("2",):
                # Before version 2 "standard" was saved for everyone (it was the default).
                out["detail"] = DEFAULTS["detail"]
            # Before version 3 chip splitting was on for everyone (it was the default).
            try:
                analysis = json.loads(out.get("analysis") or "{}")
                if isinstance(analysis, dict) and analysis:
                    analysis["split_chips"] = False
                    out["analysis"] = json.dumps(analysis)
            except ValueError:
                pass
            out["settings_version"] = SETTINGS_VERSION
        return out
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
