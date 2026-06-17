# Microscopy-Focus-QC

**Microscopy-Focus-QC** is a microscopy focus QC and all-in-focus fusion
pipeline for Nikon ND2 z-stack files from cell-culture chips. It scores local
focus across z, selects the best local z-plane per overlapping patch, and
reconstructs a single fused image with smooth overlap-add blending.

> The Python package/module path is `chip_focus_qc` (kept for backward
> compatibility). "Microscopy-Focus-QC" is the user-facing project name used in
> the GUI, reports, and documentation.

The pipeline does not train a deep learning model. It uses interpretable focus
metrics and preserves ND2 metadata alongside the QC outputs.

### Algorithm honesty and current limitations

Fusion algorithms expose explicit status metadata (`stable`, `experimental`,
`placeholder`, `stub`, `unavailable`), recorded in `fusion_scores.csv`, the
output manifest, and reports:

| Algorithm | Status | Notes |
|-----------|--------|-------|
| `patch` (patch focus blending) | stable | Real overlapping patch overlap-add fusion. |
| `max_focus` | stable | Fast per-pixel max-gradient z selection. |
| `best_z` | stable | Single best global z-plane baseline. |
| `pyramid` | **placeholder** | Not implemented; falls back to `patch` with a recorded reason. |
| `wavelet` | **placeholder** | Not implemented; requires PyWavelets; falls back to `patch`. |
| `deep_edof` | **stub** | Interface only; blocked from running until a validated model is configured. |

When a requested method cannot honestly run, the engine falls back to a real
method and records `algorithm_fallback_reason`. Quality mode requests `pyramid`
and, because it is a placeholder, falls back to stronger `patch` settings while
recording `quality_mode_fallback_to_patch`.

**GPU:** a CUDA device is *detected and logged* for future use, but **no fusion
algorithm currently runs on a GPU**. All algorithms execute on the CPU
(`numpy_cpu` backend). `--device cuda` does not accelerate processing; `--require-gpu`
fails fast rather than implying acceleration.

### Phase 1.7 validation status

Phase 1.7 implements **real region-aware fusion** (biological-ROI / cell-texture /
hardware-edge / artifact masks, region-aware focus-improvement metrics,
confidence- and artifact-aware blending, adaptive per-stack parameters) and a
**real multi-scale Laplacian pyramid** fusion algorithm (not a wrapper around
max-focus).

On the **currently available ND2 validation set, the pipeline recommends the
best-z reference for every true multi-z stack** — fused images are not better than
best-z in biologically relevant regions on this data. **This does not mean the
fusion engine failed.** The available dataset is not suited to proving fusion
benefit: half the files are single-z, and the multi-z stacks are dominated by chip
hardware with sparse, low-contrast cells and weak focus variation across z. The
region-aware metrics correctly detect the absence of complementary focus
information and route to best-z.

Fused images are **computational reconstructions**. Use a fused image only when the
region-aware metrics (`biological_roi_focus_improvement`,
`cell_texture_focus_improvement`, `confidence_weighted_focus_improvement`) and the
recorded `recommended_output_type` support it. Never treat a fused image as raw
quantitative intensity data without assay-specific validation.

### Required validation dataset

To properly validate fusion benefit, acquire z-stacks that actually contain
complementary focus information:

- **True multi-z stacks only** (exclude single-plane acquisitions).
- **Cell-rich fields** (dense, biologically relevant content, not empty chip area).
- **Visible focus variation across regions** (e.g. tilted samples where different
  areas are sharp on different planes).
- **15 to 40 z-planes** where possible.
- **Metadata including** z-step size, objective, exposure, channel, and a
  human-provided **manual best-z** per field for ground-truth comparison.

## Install

Use Python 3.10 or newer.

```bash
pip install -e .
```

Optional blur-effect scoring requires scikit-image:

```bash
pip install -e ".[blur]"
```

The GUI uses PySide6 in this Anaconda environment because PyQt6's Qt DLLs fail
to load here. Install the GUI dependency once if needed:

```bash
pip install PySide6
```

On machines where PyQt6 is known to work, you can force it with
`CHIP_FOCUS_QC_QT_API=pyqt6`.

## Run Fusion

```bash
python -m chip_focus_qc fuse --input ./pictures --output ./outputs --patch-size 96 --patch-stride 48
```

For adaptive mode, let the engine select patch size, stride, algorithm, and
resource settings per z-stack:

```bash
python -m chip_focus_qc fuse --input ./pictures --output ./outputs --mode auto --device auto
```

Available presets are `auto`, `fast`, `balanced`, `quality`, `low_memory`, and
`microscope_online_prototype`. Resource controls include `--device`,
`--target-cpu-fraction`, `--target-memory-fraction`, `--max-workers`,
`--chunk-size`, and `--gpu-memory-fraction`.

For backward compatibility, omitting the subcommand now runs the default
workflow, which is fusion:

```bash
python -m chip_focus_qc --input ./pictures --output ./outputs
```

The legacy best-z QC workflow is still available:

```bash
python -m chip_focus_qc qc --input ./pictures --output ./outputs --patch-size 96
```

You can also use the installed console command for the default workflow:

```bash
chip-focus-qc fuse --input ./pictures --output ./outputs
```

The default configuration lives at:

```text
configs/focus_qc.yaml
```

## Outputs

The fusion workflow writes:

- `outputs/fused_images/<series>_fused.tif`
- `outputs/z_maps/<series>_z_map.npy` and `.png`
- `outputs/confidence_maps/<series>_confidence_map.npy` and `.png`
- `outputs/best_z_references/<series>_best_z_reference.png`
- `outputs/focus_scores/fusion_scores.csv`
- `outputs/focus_scores/fusion_scores.parquet`
- `outputs/focus_scores/<series>_patch_focus_scores.npz`
- `outputs/algorithm_comparisons/<series>_algorithm_report.json`
- `outputs/previews/<series>_fused.png`
- `outputs/heatmaps/<series>_focus_heatmap.png`
- `outputs/masks/<series>_defocused_mask.png`
- `outputs/center_weights/<series>_center_weight_map.png`
- `outputs/focus_curves/<file>_focus_curve.json`
- `outputs/reports/focus_qc_report.html`
- `outputs/reports/fusion_report.html`
- `outputs/metadata/<series>_metadata.json`
- `outputs/labels/qc_labels.sqlite`
- `outputs/logs/fusion_parameters.json`
- `outputs/logs/performance_summary.json`
- `outputs/metadata/output_manifest.json`

The score table includes file identity, channel, time index, position index,
best global z-plane, best center-region z-plane, focus scores, defocused area
fraction, z-consistency, signal-to-noise proxy, recommendation, and warning
flags.

The fusion score table includes file identity, channel, time index, position,
number of z-planes, image size, patch size/stride, number of patches, mean
fusion confidence, unresolved patch fraction, selected-z statistics, selected
algorithm, fusion mode, resource/backend fields, automatic QC status, output
paths, and warning flags.

## Fusion Method

Fusion uses overlapping patches. For every patch location, the pipeline computes
multiple focus metrics across all z-planes, combines normalized metric scores,
selects the best-focused z-plane, estimates confidence from the best-vs-second
score gap, optionally smooths the selected-z map, and reconstructs the image:

```text
fused_sum += selected_patch * blending_window
weight_sum += blending_window
fused_image = fused_sum / weight_sum
```

Supported blending windows are `hann`, `gaussian`, `cosine`, and `uniform`.
The fused image is intended for visualization, segmentation, counting, tracking
preprocessing, and morphology analysis. It should not be treated as raw
quantitative intensity data unless validated.

## Running the GUI

Launch the graphical reviewer from the project directory:

```bash
python -m chip_focus_qc.gui
```

Or, after installing the package:

```bash
chip-focus-qc-gui
```

The GUI has two workflows:

- **Review existing results**: select the input ND2 folder and output folder;
  the GUI infers `focus_scores/fusion_scores.csv` and all internal subfolders
  automatically.
- **Run fusion**: choose an input ND2 folder, an output folder, edit fusion/QC
  parameters, and run the same backend used by the CLI in a background thread.

The GUI tabs are:

- Input/Run
- Fused Image Review
- Z-map / Confidence
- Parameters
- Human Labels
- Reports

The file list shows mean fusion confidence, unresolved patch fraction, selected
z range, and warning flags.

## Reviewing Focus QC Results

Select a row in the file list to inspect:

- fused image
- raw/best-single-z reference preview when available
- selected z-map
- confidence map
- metadata summary
- fusion report text

The z-map and confidence map help reviewers spot wrong patch selections,
block artifacts, remaining unfocused regions, and sharp debris/bubbles selected
as focus.

## Tuning Parameters

The parameter panel exposes:

- patch size
- patch stride
- fusion blending window
- center weight and center sigma
- defocus threshold mode and value
- metric weights for Laplacian, Tenengrad/Sobel, high-frequency energy, local
  contrast, and optional blur effect
- z-consistency penalty
- z smoothing and registration controls
- fusion confidence thresholds
- output dtype and save options
- recommendation thresholds

When fusion is run from the GUI, the run is recorded in
`outputs/labels/qc_labels.sqlite` in the fusion tables.

## Saving Human Labels

For each fused image, a reviewer can mark labels such as `good_fusion`,
`wrong_patch_selection`, `block_artifacts`, `debris_selected`,
`bubble_selected`, `unfocused_regions_remain`, `good_for_cell_segmentation`,
or `bad_for_cell_segmentation`. Reviewers can add comments, reject a sample,
or approve it for downstream segmentation.

Labels are saved to:

```text
outputs/labels/qc_labels.sqlite
```

## Exporting Labels

Click **Export labels** in the GUI to write:

```text
outputs/labels/human_labels.csv
outputs/labels/human_labels.parquet
```

These exports can be joined with downstream segmentation or tracking results
using file name, file path, channel, time index, and position index.

## Biological Logic

The best image is not simply the one with the strongest global edge response.
Sharp chip borders, bubbles, scratches, and debris can dominate global focus
metrics while cells in the center are blurred.

`chip_focus_qc` therefore:

1. Splits each 2D plane into local patches.
2. Computes multiple local focus metrics:
   - variance of Laplacian
   - Tenengrad / Sobel gradient energy
   - high-frequency energy
   - local contrast
   - optional `skimage.measure.blur_effect`, converted so higher is better
3. Normalizes metrics across the z-stack for the same series.
4. Combines them into a patch-wise focus map.
5. Applies a Gaussian center prior:

```text
w = (1 - center_weight) * uniform + center_weight * exp(-r^2 / (2*sigma^2))
```

The weights are normalized to sum to one, so focus scores remain comparable
across image sizes. A high `center_weight` makes central cell-culture regions
dominate the final ranking while still retaining some border information.

For z-stacks, the pipeline reports:

- best global z-plane
- best center-region z-plane
- per-patch best z-plane internally
- z-consistency score across central patches

Low z-consistency suggests uneven focus, tilted samples, or a chip region that
cannot be represented well by a single z-plane.

## Development

Run tests:

```bash
pytest
```

The tests use synthetic arrays and do not require ND2 files.
