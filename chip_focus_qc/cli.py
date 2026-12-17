from __future__ import annotations

import argparse
import logging
from pathlib import Path

from chip_focus_qc.config import FocusQCConfig
from chip_focus_qc.fusion_pipeline import run_fusion_pipeline
from chip_focus_qc.pipeline import run_pipeline


def _parse_int_list(value: str | None) -> list[int] | None:
    if value is None or value.strip() == "":
        return None
    return [int(item.strip()) for item in value.split(",")]


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=Path("configs/focus_qc.yaml"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--patch-size", type=int)
    parser.add_argument("--mode", choices=("auto", "fast_preview", "balanced", "quality", "baseline", "fast", "low_memory", "microscope_online_prototype"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--resource-profile", choices=("auto", "fast", "balanced", "quality", "low_memory", "low-memory"))
    parser.add_argument("--target-cpu-fraction", type=float)
    parser.add_argument("--target-memory-fraction", type=float)
    parser.add_argument("--max-workers")
    parser.add_argument("--chunk-size")
    parser.add_argument("--gpu-memory-fraction", type=float)
    parser.add_argument("--require-gpu", action="store_true", default=None)
    parser.add_argument("--channels", type=_parse_int_list)
    parser.add_argument("--time-indices", type=_parse_int_list)
    parser.add_argument("--positions", type=_parse_int_list)
    parser.add_argument("--include-blur-effect", action="store_true", default=None)
    parser.add_argument("--log-level", default="INFO")


def _add_qc_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--center-weight", type=float)
    parser.add_argument("--center-sigma", type=float)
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


def _add_fusion_args(parser: argparse.ArgumentParser) -> None:
    _add_qc_args(parser)
    parser.add_argument("--patch-stride", type=int)
    parser.add_argument("--algorithm", choices=(
        "auto", "patch", "patch_overlap_add", "hard_patch_best_plane", "hard_patch",
        "pyramid", "wavelet", "max_focus", "best_z", "deep_edof"))
    parser.add_argument("--fusion-window-type", choices=("hann", "gaussian", "cosine", "uniform"))
    parser.add_argument("--z-smoothing-enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--z-smoothing-strength", type=float)
    parser.add_argument("--registration-enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--registration-method", choices=("phase_cross_correlation", "none"))
    parser.add_argument("--min-fusion-confidence", type=float)
    parser.add_argument("--max-unresolved-patch-fraction", type=float)
    parser.add_argument("--output-dtype", choices=("uint8", "uint16", "float32"))
    parser.add_argument("--save-tiff", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--save-png-preview", action=argparse.BooleanOptionalAction, default=None)
    # Phase 1.8: gate transparency + optional post-processing
    parser.add_argument("--disable-do-no-harm-gate", action="store_true", default=None,
                        help="Save the ungated fusion candidate as the primary fused image (for validation).")
    parser.add_argument("--save-ungated-candidate", action="store_true", default=None,
                        help="Always save the ungated fusion candidate, even when the gate is enabled.")
    parser.add_argument("--enable-postprocessing", action="store_true", default=None,
                        help="Run conservative post-processing after the gated recommendation.")
    parser.add_argument("--postprocess-method",
                        choices=("none", "classical", "n2v_plugin", "care_plugin", "deconvolution_plugin"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m chip_focus_qc",
        description="Focus QC and all-in-focus fusion for Nikon ND2 cell-culture chip z-stacks.",
    )
    subparsers = parser.add_subparsers(dest="command")

    focus = subparsers.add_parser(
        "focus", help="Make all-in-focus images (simple, recommended workflow)."
    )
    focus.add_argument("--input", type=Path, required=True,
                       help="ND2/TIFF/PNG/JPEG file or a folder of ND2/TIFF files.")
    focus.add_argument("--include-pictures", action="store_true",
                       help="With a folder: also use PNG/JPEG pictures (e.g. already focused images).")
    focus.add_argument("--pixel-size", type=float, default=0.0,
                       help="Pixel size in um for pictures that do not record one.")
    focus.add_argument("--output", type=Path, required=True, help="Output folder.")
    focus.add_argument("--detail", choices=["maximum", "standard"], default="maximum",
                       help="maximum (default) follows fine structures; standard is a little faster.")
    focus.add_argument("--device", choices=["auto", "cuda", "cpu", "numpy"], default="auto")
    focus.add_argument("--log-level", default="INFO")
    focus.add_argument("--measure", action="store_true",
                       help="Also measure nuclei, stained area, orientation (epsilon) and thickness.")
    focus.add_argument("--split-chips", action="store_true",
                       help="The images show chips: split them and measure every chip separately.")
    focus.add_argument("--chips", type=int, default=None,
                       help="Chips per image (implies --split-chips; default: detect).")
    focus.add_argument("--no-split", action="store_true", help=argparse.SUPPRESS)  # old default, kept
    focus.add_argument("--channel", default="auto", help="Channel to measure (default: myosin/FITC).")
    focus.add_argument("--no-bandpass", action="store_true")
    focus.add_argument("--bandpass-large", type=float, default=40.0)
    focus.add_argument("--bandpass-small", type=float, default=3.0)
    focus.add_argument("--no-equalize", action="store_true")
    focus.add_argument("--no-thickness", action="store_true")
    focus.add_argument("--no-thickness-brightfield", action="store_true",
                       help="Skip thickness on images that have only brightfield.")
    focus.add_argument("--no-orientation", action="store_true")
    focus.add_argument("--no-nuclei", action="store_true",
                       help="Skip nuclei count, stained area and fusion index.")
    focus.add_argument("--also-without-scale-bar", action="store_true",
                       help="Also save every picture (PNG) without its scale bar, in 'Without scale bar'.")
    focus.add_argument("--include-nikon-focused", action="store_true",
                       help="Also use Nikon 'Focused EDF' files (as-is) instead of skipping them.")
    focus.add_argument("--fluorescence", choices=["max", "edf"], default="max",
                       help="Fluorescence channels: max = brightest plane per pixel (max projection, "
                            "default); edf = sharpest plane per pixel, as for brightfield.")
    focus.add_argument("--epsilon-area", choices=["channel", "whole"], default="channel",
                       help="Where epsilon is measured: the central channel of each chip (default, "
                            "automatic) or the whole chip.")

    fuse = subparsers.add_parser("fuse", help="Run all-in-focus z-stack fusion.")
    _add_shared_args(fuse)
    _add_fusion_args(fuse)

    qc = subparsers.add_parser("qc", help="Run legacy best-z focus QC.")
    _add_shared_args(qc)
    _add_qc_args(qc)

    _add_shared_args(parser)
    _add_fusion_args(parser)
    return parser


def _config_from_args(args: argparse.Namespace) -> FocusQCConfig:
    config = FocusQCConfig.from_yaml(args.config) if args.config.exists() else FocusQCConfig()
    overrides = {
        "input": args.input,
        "output": args.output,
        "patch_size": args.patch_size,
        "mode": args.mode,
        "device": args.device,
        "resource_profile": args.resource_profile.replace("-", "_") if args.resource_profile else None,
        "auto_parameters": False if args.patch_size is not None or getattr(args, "patch_stride", None) is not None else None,
        "target_cpu_fraction": args.target_cpu_fraction,
        "target_memory_fraction": args.target_memory_fraction,
        "max_workers": int(args.max_workers) if args.max_workers and args.max_workers != "auto" else args.max_workers,
        "chunk_size": int(args.chunk_size) if args.chunk_size and args.chunk_size != "auto" else args.chunk_size,
        "gpu_memory_fraction": args.gpu_memory_fraction,
        "require_gpu": args.require_gpu,
        "patch_stride": getattr(args, "patch_stride", None),
        "algorithm": getattr(args, "algorithm", None),
        "fusion_window_type": getattr(args, "fusion_window_type", None),
        "center_weight": getattr(args, "center_weight", None),
        "center_sigma": getattr(args, "center_sigma", None),
        "defocus_threshold_mode": getattr(args, "defocus_threshold_mode", None),
        "defocus_threshold_value": getattr(args, "defocus_threshold_value", None),
        "laplacian_weight": getattr(args, "laplacian_weight", None),
        "tenengrad_weight": getattr(args, "tenengrad_weight", None),
        "high_frequency_weight": getattr(args, "high_frequency_weight", None),
        "local_contrast_weight": getattr(args, "local_contrast_weight", None),
        "blur_effect_weight": getattr(args, "blur_effect_weight", None),
        "z_inconsistency_penalty": getattr(args, "z_consistency_penalty", None),
        "z_smoothing_enabled": getattr(args, "z_smoothing_enabled", None),
        "z_smoothing_strength": getattr(args, "z_smoothing_strength", None),
        "registration_enabled": getattr(args, "registration_enabled", None),
        "registration_method": getattr(args, "registration_method", None),
        "min_fusion_confidence": getattr(args, "min_fusion_confidence", None),
        "max_unresolved_patch_fraction": getattr(args, "max_unresolved_patch_fraction", None),
        "output_dtype": getattr(args, "output_dtype", None),
        "save_tiff": getattr(args, "save_tiff", None),
        "save_png_preview": getattr(args, "save_png_preview", None),
        "do_no_harm_gate": False if getattr(args, "disable_do_no_harm_gate", None) else None,
        "save_ungated_candidate": True if getattr(args, "save_ungated_candidate", None) else None,
        "enable_postprocessing": True if getattr(args, "enable_postprocessing", None) else None,
        "postprocess_method": getattr(args, "postprocess_method", None),
        "min_center_focus_score": getattr(args, "min_center_focus_score", None),
        "max_defocused_area_fraction": getattr(args, "max_defocused_area_fraction", None),
        "min_z_consistency_score": getattr(args, "min_z_consistency_score", None),
        "channels": args.channels,
        "time_indices": args.time_indices,
        "positions": args.positions,
        "include_blur_effect": args.include_blur_effect,
    }
    return config.merged_with_cli(overrides)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.command == "focus":
        from chip_focus_qc.focus_images import run_focus_images

        from chip_focus_qc.analysis.pipeline import AnalysisSettings
        from chip_focus_qc.analysis.preprocess import PreprocessSettings

        if args.input.is_dir():
            patterns = ("*.nd2", "*.tif", "*.tiff") + (("*.png", "*.jpg", "*.jpeg") if args.include_pictures else ())
            files = sorted({f for pat in patterns for f in args.input.glob(pat)})
        else:
            files = [args.input]
        analysis = AnalysisSettings(
            enabled=args.measure, split_chips=(args.split_chips or args.chips is not None) and not args.no_split,
            expected_chips=args.chips, pixel_size_um=args.pixel_size,
            orientation=not args.no_orientation, thickness=not args.no_thickness,
            thickness_brightfield=not args.no_thickness_brightfield, general=not args.no_nuclei,
            orientation_area=args.epsilon_area,
            analysis_channel=args.channel,
            preprocess=PreprocessSettings(
                bandpass=not args.no_bandpass, bandpass_large_px=args.bandpass_large,
                bandpass_small_px=args.bandpass_small, equalize=not args.no_equalize,
            ),
        )

        def _progress(rows, name, i, total):
            for row in rows:
                field = "" if row["Field"] in ("", "-") else f" {row['Field']}"
                print(f"[{i}/{total}] {row['File']}{field}: {row['Quality']} - {row['Note']}", flush=True)
                if row.get("Analysis"):
                    print(f"        {row['Analysis']}", flush=True)

        run_focus_images(files, args.output, detail=args.detail, device=args.device, on_file_done=_progress,
                         analysis=analysis, skip_already_focused=not args.include_nikon_focused,
                         fluorescence=args.fluorescence, plain_pictures=args.also_without_scale_bar)
        return 0

    config = _config_from_args(args)
    command = args.command or config.workflow or "fuse"
    if command == "qc":
        run_pipeline(config)
    else:
        run_fusion_pipeline(config)
    return 0
