# Materials and Methods: image processing and analysis

Draft text for the Materials and Methods section. Fill in the bracketed items.

## Image processing and quantification of myotube alignment and thickness

Z-stacks were acquired on a Nikon [microscope, objective, z-step] and processed with
custom Python software (Microscopy-Focus-QC v0.4.4.2, available [on request / at URL]).
Fluorescence z-stacks were combined by maximum-intensity projection. Brightfield
all-in-focus images were generated from each z-stack by per-pixel depth selection:
for every pixel and z-plane, a local focus measure (energy of the Laplacian of the
lightly denoised image, averaged over a Gaussian neighbourhood of ~4.4 µm) was computed,
each pixel was assigned the plane of maximal focus, the resulting depth map was smoothed
by confidence-weighted Gaussian averaging (σ ≈ 6 µm), and output pixels were taken from
the smoothed depth by linear interpolation between the two nearest planes, preserving the
original 16-bit intensities. For large images the depth map was estimated on a 2-4x binned
copy and interpolated back to full resolution. Each channel was processed independently. Images containing
several chips were divided into one image per chip by detecting the separate tissue
regions, and every chip and channel was saved as a separate file. The identity of each
channel (fluorescence or transmitted light, display colour, nuclear stain) was taken from
the acquisition metadata stored in the image files (modality and excitation/emission
wavelengths).

Nuclei were counted in the nuclear stain [DAPI / Hoechst]: the image was band-pass filtered
with a difference of Gaussians matched to a nucleus radius of 5 µm (σ ≈ 3.5 µm and 15 µm),
and nuclei were detected as local maxima at least 4.5 µm apart and above the image noise
level (median + 2 robust standard deviations of the filtered image). Nuclear density was
expressed per mm² of analysed area. The myosin-positive area was obtained by Otsu
thresholding of the lightly smoothed (σ = 1.5 µm) myosin image, excluding objects smaller
than 50 µm², and expressed as a percentage of the analysed area. The fusion index was
calculated as the percentage of nuclei located within the myosin-positive area. Padding
outside the recorded field was excluded. Because nuclei overlapping in the projection of a
3D tissue are counted once, nuclear counts in thick constructs are a lower bound.

Myotube orientation was quantified on the myosin channel within the central channel of
each chip (the narrow region between the two wells, detected automatically from the tissue
outline [or: selected manually; or: in the whole image]) [if rotated: after rotating the
image by X° (cubic interpolation, image size kept; the analysed area was restricted to the
largest rectangle inside the rotated field)] using the same
processing chain as in Fiji/ImageJ [ref], re-implemented to reproduce the ImageJ
algorithms: FFT bandpass filter (large structures down to 40 px, small structures up to
3 px, autoscaling with saturation), histogram equalization (Enhance Contrast, "Equalize
histogram"), conversion to 8-bit, and the Directionality analysis (Fourier components
method, 90 orientation bins between −90° and 90°) [Tinevez, Directionality plugin]. The
resulting orientation histogram was fitted with a circular orientation distribution
function, f(θ) = A(1 − ε²)/(1 + ε² − 2ε cos 2(θ − θ₀)), where ε (0 ≤ ε < 1) is the
order parameter (0 for isotropic, approaching 1 for perfectly aligned myotubes) and θ₀
the preferred direction. The amplitude A was fixed by normalisation, A = Σy/Σf, so ε and
θ₀ were the only free parameters. They were estimated by bounded nonlinear least squares
(multiple starting angles, solution with the lowest residual sum of squares retained).
One ε value was obtained per chip; the goodness of fit (R²) was recorded for each fit.

Myotube thickness was measured on the same myosin images (whole chip). After background
subtraction (lower envelope: 10th percentile over 60 µm, smoothed) and light smoothing
(σ = 1 µm), myosin-positive structures were detected as pixels brighter than 30% of the
local maximum (30 µm neighbourhood, small round bright debris excluded) and above a noise
floor (5 robust standard deviations). The detected regions were skeletonised and the
skeleton was divided at branch points into individual myotube segments; segments shorter
than 15 µm were excluded. Each segment's boundary was then placed at half of its own
median centre-line intensity (full width at half maximum), so dim and bright myotubes are
measured alike. The local diameter was derived from the Euclidean distance from the centre
line to this boundary, and the thickness of each myotube was taken as the median diameter
along its length. For each chip, all individual thickness values and their mean were
reported. On synthetic test images with myotubes 6–25 µm wide and brightness differing
up to 7-fold, the method recovered thickness within ±1.5 µm.

[Statistics: e.g. number of chips per condition, test used, significance level.]

## Notes for the authors (not for the paper)

- Steps and parameters used for every chip are recorded in `epsilon_summary.csv`
  (columns "Steps used" and "Parameters"); quote the values actually used.
- In ImageJ, the "saturated pixels" value has no effect when "Equalize histogram" is
  ticked, so it is not mentioned in the text above.
- ε here comes from the corrected fit with a free preferred angle θ₀ (Marco's review).
  Values are therefore not identical to the older fixed-axis Excel fit; on the example
  data, Day 10 gave 0.711 (new) versus 0.676 (old fixed-axis).
- The Directionality step is a re-implementation of Fiji's algorithm, not Fiji itself.
  It has been checked on synthetic images, but not yet against Fiji's own output on real
  data. To compare, open `_details/directionality/*_directionality_input.tif` (the exact
  8-bit image that was analysed) in Fiji and run Analyze > Directionality (Fourier
  components, 90 bins, -90 to 90). Comparing on a different image (e.g. an RGB composite
  or a projection made in Fiji) will give somewhat different histograms.
- If the areas for epsilon were drawn by hand for some images, say so; the column "Area"
  in Measurements.xlsx records it per chip.
