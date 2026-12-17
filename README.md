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

## Quick start: making sharp images (for everyone)

Your microscope records a **z-stack**: the same spot photographed at several focus
depths. Myotubes are long and not perfectly flat, so no single photo has all of
them in focus. This program looks at every pixel, finds the depth where it is
sharpest, and builds **one image where everything is in focus**.

**1. Install and start the program**

Download `Microscopy-Focus-QC-<version>-Setup.exe` from the
[Releases page](https://github.com/saeedrafieyan/Microscopy-Focus-QC/releases), run it,
and start **Microscopy-Focus-QC** from the Start menu. No Python needed. The installed
program runs on the CPU (about 5–10 s per image).

Developers can run it from source instead (uses an NVIDIA GPU when PyTorch is installed):

```
python -m chip_focus_qc.gui
```

**2. Choose your images folder** — click **Change…** next to *Images folder* and
pick the folder with your `.nd2` files. The program remembers it next time.
On small (laptop) screens the window opens smaller; long folder paths are cut off (the full
path is in the results folder button) and the option panel on the left scrolls.

**3. Tick the files** you want (or none, to be offered *all* files), keep
*Detail* on **Maximum detail (recommended)** and *Fluorescence* on **Brightest plane per pixel
(max projection)**, and press **Make focused images**.
Each result appears as soon as its file is finished (usually a few seconds).

**4. Look at the result.** Click a file on the left.
- **Composite / DAPI / FITC / DIASCOPIC** switch between the colour merge and single channels.
  In the composite, **Myosin (FITC) is green, nuclei (DAPI) are blue** and brightfield is grey.
- **◐ Compare: best single plane** shows what the sharpest *single* photo looked like —
  the view keeps its zoom, so you can flip back and forth on the same spot.
- Scroll to zoom, drag to move, **⤢ Full screen** for a big view.
- **👍 Good / 👎 Not good** (plus an optional note) records your opinion.

**What the marks mean**

| Mark | Meaning |
|------|---------|
| ✔ Good | Sharp image. Either several planes were combined, or the sample was already in focus in one plane (then that plane is used). |
| ⚠ Check | Worth a look. Usually a large part of the sample is sharpest at the very first or last plane, so it may reach beyond the depth you imaged — use a wider z-range next time. |
| ● Single plane | Only one plane was recorded; it is copied as-is. |
| ✖ Could not read | The file is damaged or incomplete. |
| greyed out | A file Nikon NIS already focused ("Focused EDF Document", "FocusedDoc"). Not refocused and left out of "process all"; tick it if you want it measured. |

**Where the results are** — press **📂 Open results folder**. Inside `Focused images/`:

| File | Use it for |
|------|------------|
| `<file>_<channel>.tif` | **Analysis** (Fiji/ImageJ, counting, measuring). 16-bit with the microscope's original intensity values and pixel size. |
| `<file>_<channel>.png` | Viewing, slides, e-mail. Has a scale bar (bottom right) when the file records the pixel size. |
| `<file>_composite.png` | Colour merge of all channels, with the same scale bar. |
| `Without scale bar/` | Only when **Also save pictures without scale bar** is ticked: the same pictures without the bar (also for chips, and for the *Nuclei & area* and *Thickness* pictures in `_details/`). |
| `<file>_composite.tif` | The fluorescence channels in one file (ImageJ composite: opens in Fiji in colour, original values). |
| `summary.csv` | One line per image with the verdict and a short explanation (opens in Excel). |
| `feedback.csv` | Your 👍/👎 ratings. |
| `_details/` | The "best single plane" images and depth maps used for comparison. You can ignore this folder. |

**Fluorescence vs brightfield.** Brightfield is combined by taking each pixel from its
sharpest plane. Fluorescence (especially confocal) is, by default, combined like Fiji's
*Z Project › Max Intensity*: each pixel keeps its brightest value. This avoids dark holes
inside smooth, bright myotubes. The old method is still available under *Fluorescence*.

**Measuring nuclei, stained area, myotube orientation (ε) and thickness**

The program reads `.nd2` and `.tif`/`.tiff` files (single images, multi-channel and
multi-page stacks, z-stacks), and pictures (`.png`, `.jpg`) — for example focused images
made earlier, to measure them again without refocusing. **What each channel is comes from the file itself**, not
from its name: whether it is fluorescence or brightfield, its colour (as set on the
microscope, e.g. a TRITC channel shown in green), and whether it is a nuclear stain
(DAPI/Hoechst, from its excitation/emission wavelengths). ND2 files always carry this;
for TIFFs it is read from OME or ImageJ metadata, and only when a file has none are
channel names used (DAPI, FITC, TRITC/TRTC, Cy5, …). To measure:

1. Tick **Also measure (nuclei, area, ε, thickness)** (on by default).
2. **Only for chips:** tick **The images show chips (split them)** and set **Chips per image**
   (e.g. **3** if every image shows three chips; *Automatic* finds the separate tissue
   regions itself). Without the tick (the default) the whole image is measured.
3. Press **Make focused images**. Click a file, then:
   - **Chips** shows how the image was split (numbered left to right, as in the tables) and,
     in cyan, the area where ε was measured;
   - **Directionality** shows the histogram and ε fit of every chip;
   - **Thickness** shows which myotubes were measured;
   - **Nuclei & area** shows the nuclei found (magenta inside the stained area, white
     outside) and the stained (myosin-positive) area outlined in yellow.
4. **Area for ε.** Without chips, ε is measured on the whole image. With chips, it is by
   default measured in the **central channel** of each chip (the narrow part between the
   two wells), found automatically; if a chip has no clear narrowing, the whole chip is used. To choose the area yourself, press **▭ Draw area**,
   drag a rectangle (one per chip) and press **↻ Measure again** (the focused images are
   reused, so this takes seconds). **Clear drawn areas** goes back to automatic.
   **Rotate** (next to it) turns an image by a few degrees (+ = clockwise, as in Fiji's
   *Image › Transform › Rotate*); the picture turns as you change the value, and
   **↻ Measure again** measures the turned image. The angle is kept for that image and
   written to the Epsilon sheet. The focused image files themselves are not changed. When
   the whole image is measured, ε uses the largest rectangle inside the turned picture, so
   the empty corners do not count.
5. **📊 Results of this session** (top right) lists nuclei, stained area, fusion index, ε and thickness of every chip measured
   since the program was started, with its charts. **Open in new window** (or double-click
   a row) keeps a chart open, so several images can be compared side by side.

Thickness is designed for fluorescence (myosin) images. In **Settings…**, untick
**Also on brightfield-only images** to skip it for images that have only brightfield.

**Settings…** lets you switch the steps before Directionality on or off and change
their parameters: Bandpass (40 / 3 px), Equalize histogram, then 8-bit and Directionality
(always on). It also sets which channel is measured (automatic = myosin/FITC) and the
**pixel size of pictures** that do not record one (plain PNG/JPEG). Pictures saved by
this program carry their pixel size and channel name (and their scale bar is removed
before measuring); a picture with a TIFF of the same name next to it takes the TIFF's
pixel size. Colour pictures are split into red, green and blue (blue = nuclei). The steps
and parameters used are recorded for every image.

Results, also in `Focused images/`, are collected in **`Measurements.xlsx`** (all images
measured in this folder; re-measured images replace their old rows):

| Sheet / file | Contents |
|------|----------|
| **Nuclei and area** | **One row per chip:** number of **nuclei** and nuclei per mm² (nuclear stain), **positive area** (% of the area covered by the myosin or other stain) and its mean intensity, and the **fusion index** (% of nuclei inside the stained area). Works for any sample with a nuclear and/or a cytoplasmic stain. |
| **Epsilon** | **One row per chip:** file, chip, channel, **ε**, preferred angle θ₀, fit R², Fiji-style Gaussian fit values, the area used (automatic channel / drawn / whole chip), steps and parameters. |
| **Thickness per chip** | Number of myotubes measured, **mean**, median, SD, min and max thickness (µm). |
| **Thickness all myotubes** | **Every measured myotube:** file, chip, myotube number, thickness and length (µm). |
| **Directionality histograms** | The full histogram (90 directions) and the ε fit of every chip, one column pair per chip. |
| `Chips/<file>_chip<k>_<channel>.tif` | Each chip and channel as a separate image (16-bit, original values, pixel size), plus `..._chip<k>_composite.tif`. |
| `_details/directionality/` | Per chip: a plot of the histogram with the ε fit, and `..._directionality_input.tif`, the exact 8-bit image given to Directionality (open it in Fiji and run Directionality to compare). |
| `_details/thickness/` | Per chip: an image showing which myotubes were measured (outlines green, centre lines magenta). |

If `Measurements.xlsx` is open in Excel while images are processed, a time-stamped copy
is written instead.

ε comes from the corrected CODF fit (preferred angle θ₀ fitted together with ε, amplitude
fixed by normalisation). It reproduces the corrected Excel workbook exactly. The text for
the Materials and Methods section is in [docs/methods.md](docs/methods.md).

**Command line (optional)**

```
python -m chip_focus_qc focus --input "D:\My images" --output "D:\My images"
```

Maximum detail is the default (`--detail standard` is a little faster); `--device cpu` avoids the graphics card.
Add `--measure` to also measure nuclei, stained area, ε and thickness (`--split-chips` or
`--chips 3` to split chips; `--include-pictures` to also take PNG/JPEG files from the folder,
`--pixel-size 0.65` for pictures without one, `--also-without-scale-bar` for copies of the pictures without the bar)
(`--no-nuclei`, `--no-bandpass`, `--no-equalize`, `--no-thickness`, `--no-thickness-brightfield`, `--channel FITC`,
`--epsilon-area whole` adjust it). `--fluorescence edf` uses the sharpest-plane method for
fluorescence too.

**How good is it?** On the Nikon EDF documents in `newpics/`
(`scripts/compare_with_nikon.py`), our images reach on average **0.94 of the Nikon
EDF sharpness in the tissue** (Myosin 10×: 0.99, 20×: 0.92), versus 0.77 for the
best single plane. The whole 41-file `newpics` set takes about a minute of compute on
the GPU. **Known limitation:** in brightfield stacks that span a very large depth
(e.g. 21 planes × 15 µm), ripple-like patterns from far-out-of-focus planes can be
picked up as "sharp"; use *Compare* to check such images.

**Advanced…** (top right) opens the older, detailed fusion-QC window with all
diagnostics and parameters. Everything below this section describes that
advanced workflow.

---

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

**GPU:** the default *Make focused images* engine (`core/depth_edf.py`, `focus`
command) runs on a CUDA GPU through PyTorch when available (limited to ~70% of GPU
memory), otherwise on the CPU (PyTorch, ~70% of cores; SciPy as last fallback).
The advanced `fuse` algorithms below still run on the CPU only (`numpy_cpu`).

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
