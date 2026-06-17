from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from chip_focus_qc import PROJECT_NAME, __version__


def write_output_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def read_output_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_fusion_manifest(
    *,
    table: pd.DataFrame,
    config: dict[str, Any],
    input_dir: Path,
    output_dir: Path,
    fusion_scores_csv: Path,
    algorithm_specs: dict[str, Any],
) -> dict[str, Any]:
    """Assemble a traceable manifest for a fusion run.

    Every record carries the software version, the resolved algorithm and its
    status, and any fallback reason so outputs trace back to the ND2 source,
    parameters, algorithm, and software version.
    """

    records: list[dict[str, Any]] = table.to_dict(orient="records") if not table.empty else []
    return {
        "project_name": PROJECT_NAME,
        "software_package": "chip_focus_qc",
        "software_version": __version__,
        "workflow": "adaptive_focus_fusion",
        "input_folder": str(input_dir),
        "output_folder": str(output_dir),
        "fusion_scores_csv": str(fusion_scores_csv),
        "parameters": config,
        "algorithm_specs": algorithm_specs,
        "num_records": len(records),
        "records": records,
    }
