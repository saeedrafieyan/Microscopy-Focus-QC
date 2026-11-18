# Materials and Methods: image processing and analysis

Draft text for the Materials and Methods section. Fill in the bracketed items.

## Image processing and quantification of myotube alignment and thickness

Z-stacks were acquired on a Nikon [microscope, objective, z-step] and processed with
custom Python software (Microscopy-Focus-QC v0.3.0, available [on request / at URL]).
All-in-focus images were generated from each z-stack by per-pixel depth selection:
for every pixel and z-plane, a local focus measure (energy of the Laplacian of the
lightly denoised image, averaged over a Gaussian neighbourhood of ~4.4 µm) was computed,
each pixel was assigned the plane of maximal focus, the resulting depth map was smoothed
by confidence-weighted Gaussian averaging (σ ≈ 6 µm), and output pixels were taken from
the smoothed depth by linear interpolation between the two nearest planes, preserving the
original 16-bit intensities. Each channel was processed independently. Images containing
several chips were divided into one image per chip by detecting the separate tissue
regions, and every chip and channel was saved as a separate file.

Myotube orientation was quantified on the myosin channel of each chip using the same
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

Myotube thickness was measured on the same myosin images. After background subtraction
(Gaussian, σ = 60 µm) and light smoothing (σ = 0.7 µm), myosin-positive regions were
segmented with an iterative intermediate-means threshold, so that boundaries lie at half
the local signal height. The segmented regions were skeletonised and the skeleton was
divided at branch points into individual myotube segments; segments shorter than 15 µm
were excluded. The local diameter along each segment was derived from the Euclidean
distance from the centre line to the segment boundary, and the thickness of each myotube
was taken as the median diameter along its length. For each chip, all individual
thickness values and their mean were reported. On synthetic test images of known width
(5–40 µm), the method recovered thickness within ±1.2 µm.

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
  data. Comparing a few images in Fiji before publication is recommended.
