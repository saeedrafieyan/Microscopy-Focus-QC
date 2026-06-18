from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


OUTPUT_SUBFOLDERS = [
    "fused_images",
    "z_maps",
    "confidence_maps",
    "region_masks",
    "best_z_references",
    "fusion_candidates_ungated",
    "postprocessed_images",
    "replacement_masks",
    "improvement_heatmaps",
    "focus_scores",
    "algorithm_comparisons",
    "previews",
    "heatmaps",
    "masks",
    "center_weights",
    "focus_curves",
    "metadata",
    "reports",
    "labels",
    "logs",
    "qa_optional",
    "adaptive_acquisition_simulations",
    "acquisition_plans",
]


@dataclass(frozen=True, slots=True)
class OutputLayout:
    root: Path
    fused_images: Path
    z_maps: Path
    confidence_maps: Path
    region_masks: Path
    best_z_references: Path
    fusion_candidates_ungated: Path
    postprocessed_images: Path
    replacement_masks: Path
    improvement_heatmaps: Path
    focus_scores: Path
    algorithm_comparisons: Path
    previews: Path
    heatmaps: Path
    masks: Path
    center_weights: Path
    focus_curves: Path
    metadata: Path
    reports: Path
    labels: Path
    logs: Path
    qa_optional: Path
    adaptive_acquisition_simulations: Path
    acquisition_plans: Path


def ensure_output_layout(output_dir: Path) -> OutputLayout:
    """Create and return the standard output folder layout."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: output_dir / name for name in OUTPUT_SUBFOLDERS}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return OutputLayout(root=output_dir, **paths)
