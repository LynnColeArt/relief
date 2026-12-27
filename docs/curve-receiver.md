# S2 · Silhouettes as structured light

A shadow contour can sample a continuous surface when the corresponding caster edge is known. The most valuable addition in these trials was a second or third silhouette covering different parts of the receiver. Information remained sparse between contours, even with known light.

The four labs use three distinct kinds of evidence. The analytic trials project masks extracted from photographs onto synthetic receivers. The transfer trials project those masks onto surfaces derived from measured normals. The photographic trial uses actual images and shadow annotations, with no ground-truth curvature. No physical capture series was available. All are development experiments.

## 1 · Continuous curvature

Each of 24 layouts uses three of 72 SOBA silhouettes. Render a plane, circular cylinder, spherical dome, saddle and sinusoidal surface in each layout at 192 × 144. Randomize orientation, radius and light between layouts. The plane controls numerical drift. The gallery shows seed zero. The single and three-caster columns use a quadratic. The nine-placement column includes local corrections.

We evaluate the shape operator, which describes how the surface normal changes. For height gradient g and metric G = I + ggᵀ, use the orthonormal-frame matrix

`S = G^(−1/2) Hess(z) G^(−1/2) / sqrt(1 + gᵀg)`.

Take centered differences at five-pixel spacing and count both off-diagonal entries. Divide RMS matrix error by RMS reference curvature **per scene**, then average ratios. Zero is perfect, 100% equals always predicting zero curvature, and ratios can exceed 100%. This is an error measure, not a percentage of pixels correctly recovered. Exclude planes from normalized curvature comparisons.

| Receiver | One quadratic | Merged quadratic | Three quadratic | Three local | Nine local |
|---|---:|---:|---:|---:|---:|
| Cylinder | 23.9% | 10.2% | 8.5% | 11.9% | 8.2% |
| Dome | 28.2% | 12.2% | 10.1% | 11.7% | 7.4% |
| Saddle | 21.9% | 3.2% | 2.0% | 10.1% | 6.2% |
| Waves | 103.3% | 103.9% | 102.8% | 36.2% | 28.4% |

Merged means a single exposure of the union of three coplanar cutouts. Three means three isolated shadow observations of the same receiver under the same light. Nine adds two translations of each caster. The quadratic has a strong advantage on low-order shapes. The local fit adds 35 Gaussian functions of width 35 pixels to the quadratic. Its extra freedom hurts the saddle. Adding more samples alone leaves wave curvature error at 102% or worse with a quadratic. One global fourth-degree polynomial also failed on waves (118.1%).

The two most informative comparisons are the merged and separate exposures and the separate and moved exposures. The first isolates occlusion. The second changes sampling density and spatial coverage together. Do not interpret nine placements as single-frame performance.

## 2 · Silhouette correspondence

The controlled renderer is orthographic. Each supplied caster is a planar cutout parallel to a reference plane. Its location, scale, elevation H = 42 pixel units, the horizontal light axis and the zero-mean height convention are given. Camera visibility of the receiver is assumed. Shadow intensity masks are directly observed with blur and noise. This omits the hard photographic segmentation problem.

For each half-intensity crossing at receiver coordinate (x,y), enumerate source crossings along the same row with matching polarity and displacement d in (0,65). The relation is

`d = x − x_source = q (H − z(x,y))`.

Initialize from a displacement histogram. Alternate nearest compatible edge and robust weighted surface fitting with progressively tighter residual scales. Under the mean-height convention, the constant displacement coefficient gives qH. Without the height or scale anchor a family of light and surface pairs gives the same displacement. The estimated q measures horizontal projection per height unit, not a free 3D lighting vector.

On the 96 nonplanar trials with three isolated observations, 29.5% of included transitions have competing candidates. The quadratic fit places 99.1% within 1.5 pixels of the true displacement. Mirroring each template within its bounds drops this to 16.5%. This diagnostic excludes missing transitions and measures displacement compatibility, not semantic edge identity. Choosing the closest available source crossing using truth raises compatibility to 99.1% after rounding and leaves mean curvature error essentially unchanged. Even a near-perfect contour match permits very poor interpolation.

### A constructive ambiguity

Start from a flat plane and a fixed light q = 0.65. Find two disjoint disks away from every cast edge. Inside them add opposite copies of a smooth compact cap proportional to max(0, 1 − r²/R²)³. This preserves mean height. Reproject and compare every pixel before noise.

All 24 single and 24 three-exposure pairs gave **zero maximum pixel difference**. Mean bump height was 4.98 and 3.51 pixel units respectively. These are constructed examples, not maximum possible uncertainty. Extra contours reduce the available gaps but cannot determine arbitrary fine detail inside them.

## 3 · Joint light and surface

Across four curved families the three-exposure local fit reduces average normalized height error to 11.4% and curvature error to 17.5%. Moving the same cutouts gives 6.7% height error and 12.6% curvature error. The three-exposure quadratic estimates the light ratio within about 0.1–0.4% on cylinders, domes and saddles but misses by 4.8% on waves. An inadequate surface family can bias lighting even with excellent edge matches.

For paired controls use the same geometry and observations across methods. The oracle changes correspondence only. The mirrored control deliberately breaks it. We tuned the local smoothness penalty on these development layouts after seeing the first results. Generalization needs independent scenes.

## 4 · Photographic validation and measured surfaces

### Real photographs

Use [SOBA v2](https://github.com/stevewongv/InstanceShadowDetection) with supplied object masks and reference associations. Keep casters at least 12 pixels in both dimensions and 200 pixels in area, with at least 80 visible labeled shadow pixels. Require at least 25 shadow pixels on each side of the spatial split inside the search region. This selects 213 pairs in 100 photos. Fit to alternating six-row bands, scoring only complementary bands. The ground-truth mask selects eligible pairs. Fitting sees no labels from the test bands. The gallery shows the first eligible pair in the first six scenes. Grayscale crops and mask visualizations use SOBA v2 by Wang et al., [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/).

| Caster representation and fit evidence | Linear held-out IoU | Quadratic held-out IoU |
|---|---:|---:|
| Actual silhouette, annotated training bands | .298 | .311 |
| Mirrored silhouette, annotated training bands | .256 | .259 |
| Convex hull, annotated training bands | .347 | .352 |
| Actual silhouette, detected dark regions | .061 | .062 |

The linear model hinges at the object foot with a shear and vertical scale. The quadratic permits horizontal bending with squared distance from the foot. These are image-space predictors. Their parameters do not measure physical curvature. In the dark-region control, proposals come from the whole photograph, including local context across bands, with no shadow annotation used in fitting.

The true silhouette with bending beats its linear fit in 79 pairs, loses in 59 and ties in 75. Averaging paired changes within scene before resampling 100 scenes gives +.012 IoU (95% percentile bootstrap interval +.004 to +.021, 5,000 draws). It beats the mirrored version by .050 but falls behind the hull by .040. Coarse outline carries useful information. Camera-visible detail may differ from the light-facing silhouette. The hull result also admits other explanations including blur, incomplete annotations and errors in the warp family.

### Measured receivers with simulated shadows

Use the local DiLiGenT pmsData ground-truth normal fields. Select up to three disjoint 48 × 36 patches per object with forward normal component above .45, prioritizing interior regions. Integrate slopes by a free-boundary least-squares Poisson solve. Enlarge by four and attenuate heights where needed to cap amplitude at 22 and horizontal slope at .7. These are 25 derived height fields from ten objects. They are neither direct measurements of height nor photographs of our projected patterns.

| Method | Relative height error | Relative curvature error |
|---|---:|---:|
| One quadratic | 34.9% | 90.9% |
| Three quadratic | 28.8% | 89.9% |
| Three local | 18.0% | 85.0% |
| Nine local | 10.0% | 83.3% |

With nine placements, normalized curvature error on a common interior crop is 73.9% without smoothing, 48.5% at Gaussian σ = 4, 38.0% at σ = 8 and 28.3% at σ = 16 pixels. Both curvature fields receive the same smoothing before comparison. The crop excludes another 16 pixels on each side beyond the stencil. The large gap between fine and coarse errors is why a visually plausible smooth height map cannot certify detailed curvature.

## Decision for Relief

Use the projection as a constraint on broad receiver shape. Keep confidence local to the measured traces, discount unsupported interpolation, and retain a hull alternative. The next physical validation should use independently measured curved targets and the same caster under multiple light positions. Include a camera-view silhouette and a light-view silhouette to isolate viewpoint mismatch. No solver or ComfyUI changes, depth exports or diffusion evaluations were made here.

## Replay

From the Relief checkout use NumPy, OpenCV 4.12, Pillow, pycocotools, SciPy 1.15 and DejaVu Sans. The code expects the original SOBA_v2 and DiLiGenT zip structures. The first command also creates the 72-template bank used by subsequent commands. The archive of results excludes source datasets.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=zig-out/curved
python3 bench/curve_photo.py zig-out/multi/SOBA.zip "$D"
python3 bench/curve_gallery.py zig-out/multi/SOBA.zip "$D"
python3 bench/curve_receiver.py "$D/templates.npz" "$D"
python3 bench/curve_transfer.py zig-out/DiLiGenT.zip "$D/templates.npz" "$D"
python3 bench/curve_blind.py "$D/templates.npz" "$D"
PYTHONPATH=bench python3 -m unittest test_curve_receiver
```

In curves.csv and transfer.csv, divide height_rmse by flat and curvature_error by curvature before averaging. Method union is merged, joint is three quadratic, local is three local and moved is nine local. In photo.csv the curvature column is an image warp coefficient. In blind.csv peak is measured in pixel units.
