# chip_focus_qc

`chip_focus_qc` is a production-oriented microscopy focus QC pipeline for Nikon
ND2 z-stack files from cell-culture chips. It ranks image series using local
patch focus metrics while making the biologically important center region more
important than chip borders, debris, bubbles, or other sharp non-cell artifacts.

The pipeline does not train a deep learning model. It uses interpretable focus
metrics and preserves ND2 metadata alongside the QC outputs.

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

## Run

```bash
python -m chip_focus_qc --input ./data_nd2 --output ./outputs --center-weight 0.7 --patch-size 96
```

You can also use the installed console command:

```bash
chip-focus-qc --input ./data_nd2 --output ./outputs
```

The default configuration lives at:

```text
configs/focus_qc.yaml
```

## Outputs

The pipeline writes:

- `outputs/focus_scores.csv`
- `outputs/focus_scores.parquet`
- `outputs/previews/<file>_best_z.png`
- `outputs/heatmaps/<file>_focus_heatmap.png`
- `outputs/masks/<file>_defocused_mask.png`
- `outputs/center_weights/<file>_center_weight_map.png`
- `outputs/focus_curves/<file>_focus_curve.json`
- `outputs/reports/focus_qc_report.html`
- `outputs/metadata/<series>_metadata.json`

The score table includes file identity, channel, time index, position index,
best global z-plane, best center-region z-plane, focus scores, defocused area
fraction, z-consistency, signal-to-noise proxy, recommendation, and warning
flags.

The score table also includes image dimensions, patch grid dimensions, number
of z-planes, number of channels, number of timepoints, number of positions, and
total patches analyzed.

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

- **Review existing results**: select an existing `focus_scores.csv` plus the
  output folders for previews, heatmaps, metadata, masks, center-weight maps,
  and focus curves.
- **Re-run QC**: choose an input ND2 folder, an output folder, edit QC
  parameters, and run the same backend used by the CLI in a background thread.

The left panel lists files/series with center score, recommendation, and warning
flags. The center panel shows the selected preview. The right panel shows focus
heatmaps, defocused patch masks, center-weight maps, metadata, overlay toggles,
QC parameters, and human review labels.

## Reviewing Focus QC Results

Select a row in the file list to inspect:

- best center z-plane preview
- focus heatmap
- defocused patch mask
- center-weight map
- metadata summary
- per-z global and center focus scores

The best global z-plane and best center z-plane are both shown so reviewers can
spot cases where borders or debris drove the global metric.

## Tuning Parameters

The parameter panel exposes:

- patch size
- center weight and center sigma
- defocus threshold mode and value
- metric weights for Laplacian, Tenengrad/Sobel, high-frequency energy, local
  contrast, and optional blur effect
- z-consistency penalty
- recommendation thresholds

When QC is re-run from the GUI, the run is recorded in
`outputs/qc_labels.sqlite` in the `parameter_runs` table.

## Saving Human Labels

For each image/series, a reviewer can mark labels such as `good_focus`,
`wrong_best_z`, `tilted_sample`, `edge_artifact`, `bubble_or_debris`, or
`good_for_cell_counting`. Reviewers can accept the recommended best z-plane,
override it manually, add comments, reject a sample, or approve it for
downstream segmentation.

Labels are saved to:

```text
outputs/qc_labels.sqlite
```

## Exporting Labels

Click **Export labels** in the GUI to write:

```text
outputs/human_labels.csv
outputs/human_labels.parquet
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
