from __future__ import annotations

import argparse
import logging
from pathlib import Path

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.pipeline import run_pipeline


def _parse_int_list(value: str | None) -> list[int] | None:
    if value is None or value.strip() == "":
        return None
    return [int(item.strip()) for item in value.split(",")]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m chip_focus_qc",
        description="Center-weighted focus QC for Nikon ND2 cell-culture chip z-stacks.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/focus_qc.yaml"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--center-weight", type=float)
    parser.add_argument("--center-sigma", type=float)
    parser.add_argument("--patch-size", type=int)
    parser.add_argument("--defocus-threshold-mode", choices=("quantile", "absolute"))
    parser.add_argument("--defocus-threshold-value", type=float)
    parser.add_argument("--laplacian-weight", type=float)
    parser.add_argument("--tenengrad-weight", type=float)
    parser.add_argument("--high-frequency-weight", type=float)
    parser.add_argument("--local-contrast-weight", type=float)
    parser.add_argument("--blur-effect-weight", type=float)
    parser.add_argument("--z-consistency-penalty", type=float)
    parser.add_argument("--min-center-focus-score", type=float)
    parser.add_argument("--max-defocused-area-fraction", type=float)
    parser.add_argument("--min-z-consistency-score", type=float)
    parser.add_argument("--channels", type=_parse_int_list)
    parser.add_argument("--time-indices", type=_parse_int_list)
    parser.add_argument("--positions", type=_parse_int_list)
    parser.add_argument("--include-blur-effect", action="store_true", default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = FocusQCConfig.from_yaml(args.config) if args.config.exists() else FocusQCConfig()
    config = config.merged_with_cli(
        {
            "input": args.input,
            "output": args.output,
            "center_weight": args.center_weight,
            "center_sigma": args.center_sigma,
            "patch_size": args.patch_size,
            "defocus_threshold_mode": args.defocus_threshold_mode,
            "defocus_threshold_value": args.defocus_threshold_value,
            "laplacian_weight": args.laplacian_weight,
            "tenengrad_weight": args.tenengrad_weight,
            "high_frequency_weight": args.high_frequency_weight,
            "local_contrast_weight": args.local_contrast_weight,
            "blur_effect_weight": args.blur_effect_weight,
            "z_inconsistency_penalty": args.z_consistency_penalty,
            "min_center_focus_score": args.min_center_focus_score,
            "max_defocused_area_fraction": args.max_defocused_area_fraction,
            "min_z_consistency_score": args.min_z_consistency_score,
            "channels": args.channels,
            "time_indices": args.time_indices,
            "positions": args.positions,
            "include_blur_effect": args.include_blur_effect,
        }
    )
    run_pipeline(config)
    return 0
