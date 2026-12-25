# G7 · Single measured-light captures

Each estimate consumes one frame and its measured direction. No other
exposure, reconstructed albedo or reference geometry enters the estimate.
We tested one crop per object with an open orthographic grid, constant
unit reflectance, no fill light, linear intensity scale, forward differences,
flat initialization, 100 outer and 200 inner steps. Outputs include the
last accepted iterate on a limit. The synthetic pinhole checks are separate.

## Results

| Collection | Objects | Flat normal MAE | Dense normal MAE | Improved | Converged |
|---|---:|---:|---:|---:|---:|
| Harvard | 7 | 28.30° | 20.20° | 7/7 | 3/7 |
| DiLiGenT | 10 | 29.31° | 44.67° | 3/10 | 6/10 |

MAE here is the mean angular separation of unit normals. The baseline
always faces the camera. Equal object weighting and 10,000 object bootstrap
draws give 95% percentile intervals for the dense minus flat difference
of [−13.44°, −3.26°] and [+2.81°, +28.38°], respectively. They describe
the sampled objects only. We ran no per-object optimization of settings.

- **Harvard cat** improved from 24.82° to 6.85° despite exhausting the
  iteration budget. On **scholar**, angular error improved slightly while
  height RMSE increased from 8.09 to 10.39 pixels. On **pig** the signed
  horizontal difference gain is negative at both tested spacings.
- **DiLiGenT cow** converged to 41.10° against an 8.08° flat baseline.
  **Harvest** converged to 85.88° against 30.73°. With reference normals
  substituted into the uniform diffuse model, the normalized exposure
  already disagrees by 0.55 and 0.90 RMS respectively. This rejects the
  combined lighting, reflectance and exposure assumptions on those crops.
  It does not isolate gloss, occlusion, registration or paint individually.

See the [Harvard scores](../bench/results/dense/captures.csv) and
[DiLiGenT scores](../bench/results/dense/diligent.csv). Both scripts
differentiate the output with centered differences for scoring, remove
two border pixels, and score only valid reference normals. The
`shift_deg` column gives the largest mean angle after moving predictions
by one pixel in each cardinal direction. Actual registration error and
reference bandwidth are unknown. Heights are compared after removing
a constant, with no sign or scale fit. The Harvard gains regress signed
horizontal increments at 1 and 8 pixels against the reference. These are
spacing probes, not optical resolution measurements.

## Sources and reproduction

Use the original project pages to review access terms and download the
archives separately. Their authors retain rights to the datasets. The
Relief MIT license covers our implementation. No source images, reference
maps or third-party code are bundled. The scripts accept the archives
with the recorded SHA-256 digests and never execute downloaded code.

1. [Xiong et al., From Shading to Local Shape](https://vision.seas.harvard.edu/qsfs/Data.html).
   Save the authors' PSData.zip in `zig-out/`. The
   [reader](../bench/reconstruction/captures.py) uses Image_01.png, divided
   by its 99th percentile, and the corresponding chrome-sphere direction.
   The PNG scale follows their processing example. Linearity was not
   independently measured. The script never reads the refined direction
   for inference. It reverses the MATLAB reference rows, flips normal
   and light y and z, and negates reference depth. Their multi-exposure
   photometric reference shares modeling assumptions with our estimator.
   An initial fixed-center trial had no reference on lizard. The revised
   image-only rule uses the nearest 48 × 48 crop on a 12-pixel grid with
   over 95% of input pixels above 20/255. This moved only lizard. These
   are exploratory results following that protocol adjustment.
2. [Shi et al., A Benchmark Dataset and Evaluation for Non-Lambertian
   and Uncalibrated Photometric Stereo, TPAMI 2019](https://sites.google.com/site/photometricstereodata/single).
   Use the main DiLiGenT.zip in `zig-out/`. The
   [reader](../bench/reconstruction/diligent.py) takes the first named
   16-bit PNG, divides channels by the supplied light intensities, averages
   RGB, and normalizes by the foreground 99th percentile. It uses the nearest
   fully masked 32 × 32 crop to the mask centroid on an eight-pixel grid.
   The supplied directions and normals use y up and z toward the camera.
   We negate both axes and leave image rows in raster order. The sphere
   provides an axis check. Absolute albedo and exposure remain assumptions.

With Python 3.12, NumPy, SciPy, Pillow and ImageMagick's `convert` available,
run the following from the repository root after installing the headless
executable. The curated crops differ in size and reference type. Do not
pool the collections.

```sh
python3 bench/reconstruction/captures.py
python3 bench/reconstruction/diligent.py
```

No physical microrelief claim follows. A matte standard, flat printed
control, magnification calibration and independent profilometry remain
necessary for that measurement. These crops are also too small for
population claims by material class.
