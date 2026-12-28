# S2 · Where to trust shape and where to preserve detail

The most useful result was the separation of three questions. Where does the evidence constrain geometry? Which spatial frequencies should change? How much of the available display range goes to relief? The same array cannot generally preserve both calibrated broad amplitude and the old relative contrast after an automatic stretch.

**For downstream processing, keep the full-scale floating-point or 16-bit split. For an 8-bit visual control, test the matched preview separately.** The matched map preserves ordering at broad scales and local contrast by reducing broad amplitude. Neither has been evaluated in diffusion generation. All code is confined to the benchmark suite.

## 1 · Observability of height, slope and bending

Use 24 three-caster layouts on cylinders, domes, saddles and waves, giving 96 synthetic scenes. The source silhouettes come from the previous SOBA template bank. The camera is orthographic, with a known horizontal light axis, known caster elevations and registrations, and zero mean receiver height. A single shadow or three isolated observations drive the same local surface fit. A separately shaded frame supplies Natural Image relief. The solver sees extracted shadow intensities plus noise, without foreground occlusion or a segmentation step. The reference for the broad reconstruction excludes the added fine ripples.

**Method.** Given final robust weights W, contour design A and penalty P, factor AᵀWA + P = LLᵀ. For the linearized height Jacobian J including fitted light scale, measure the row norms of J L⁻ᵀ. Differentiate these sensitivity vectors before taking norms to obtain slope and bending maps. Bending uses the Frobenius norm of the height Hessian, a local proxy for curvature. These are relative risk scores conditional on the fitted model and correspondences. Regularization contributes information. They are not calibrated probabilities and cannot detect every wrong model.

Evaluate every fourth pixel away from the outer eight pixels. Rank locations within each scene. Compare the mean of per-scene RMS errors in the lowest and highest risk quarters. Height is in synthetic pixel units. Slope and bending use derivatives per pixel and per pixel squared.

| Signal, three observations | Lowest risk | Highest risk | Ratio | Ratio using only distance to a trace |
|---|---:|---:|---:|---:|
| Height | 0.111 | 0.543 | 4.9× | 4.2× |
| Slope | 0.00307 | 0.0368 | 12.0× | 4.2× |
| Bending | 0.000265 | 0.00190 | 7.2× | 2.3× |

All three rankings put the safer quarter ahead in all 96 three-shadow trials. Across the evaluated grid, mean height RMS fell from 1.266 to 0.298 when moving from one to three observations. Slope fell from 0.0542 to 0.0199. The risk map distinguished derivative uncertainty much better than contour distance.

An attempted confidence blend used 1 / (1 + (height risk / 3)²). With three observations it raised relative broad error from 11.5% to 30.2%. Natural Image had insufficient low-frequency information to serve as a fallback. Keep the uncertainty map available for choosing another observation or marking unsupported regions. This experiment gives no reason to use that weight as a direct blend.

## 2 · Multiscale fusion

Use the native Natural Image CPU kernel, automatic light, convexity 0.65 and radius 16. The simulated receiver has 0.18-unit ripples and an additional painted pattern on the right. Let N be centered Natural relief and G the centered broad estimate. Apply a radial raised cosine in an orthonormal 2D cosine basis. The filter L passes wavelengths of 48 pixels and longer, tapers between 48 and 24, and is zero at 24 pixels and shorter.

**Full-scale split** is N + L(G − N). Even with a spatial gate, multiply before filtering the correction so it cannot enter the protected band. The algorithm explicitly preserves all of N's fine coefficients. Preserving their values is a design invariant. Whether they describe surface geometry is a separate empirical question.

| Controlled inputs | Relative broad RMS error | Broad spatial correlation | Relative change in raw fine band |
|---|---:|---:|---:|
| Natural alone | 101.7% | −0.187 | 0 |
| Split, one shadow | 39.3% | 0.896 | < 10⁻¹¹ |
| Split, three shadows | 11.5% | 0.987 | < 10⁻¹¹ |
| Equal average, three shadows | 51.8% | 0.984 | 147% |
| Risk weighted, three shadows | 30.2% | 0.959 | < 10⁻¹¹ |

Broad RMS is computed on nonconstant coefficients in the passband relative to the reference energy. Correlation compares low-pass images and is insensitive to rescaling. Fine change is relative RMS in the protected band. All figures are averages across scenes, with no post-fit scale alignment for broad error.

### Export matters

The 8-bit display centers at midgray and stretches each result using its own 99.5th absolute percentile. A large geometry span compresses fine contrast. The matched alternative adjusts the amplitude of L(G) to approximately restore the original display limit, retaining at least a quarter of the RMS-balanced amplitude. It uses no truth. The split16 maps directly quantize the full symmetric range without percentile clipping.

| Three-shadow or physical inputs | Fine contrast versus Natural | Fine coefficient correlation versus Natural | Exported broad correlation with truth |
|---|---:|---:|---:|
| Synthetic full split, 8-bit | 4.1% | 0.776 | 0.987 |
| Synthetic matched, 8-bit | 99.8% | 0.998 | 0.986 |
| Physical full split, 8-bit | 12.8% | 0.952 | 0.947 |
| Physical matched, 8-bit | 100.0% | 0.995 | 0.942 |

The matched preview's relative broad amplitude error was 97.1% synthetic and 91.5% physical. Its high spatial correlation describes layout only. The 16-bit full-scale split retained mean fine correlation above 0.99999 with raw Natural in both groups. The export comparisons use centered Natural. The false-color previews use the built-in spectral mapper on the same 8-bit scalar, with white-near polarity converted to distance.

### Does the fine relief point the right way?

Compare a high-pass residual (subtract Gaussian σ 3) with the known added ripples in two interior regions. With three probes the matched map using auto lighting averaged −0.489 correlation on clean material and −0.137 under painted stripes. Fitting light direction by robust regression of smoothed luminance against the reconstructed normals and rerunning Natural in manual mode raised these to +0.758 and +0.229. Mean azimuth error was 13.65°. The supplied true azimuth on unfused Natural gave +0.842 and +0.263. These are controlled shading tests. A preserved texture can remain an inverted surface or a paint artifact. The guided variant deliberately changes the fine signal and is separate from the preservation test.

## 3 · Competing light-facing silhouettes

Reuse the 213 annotated pairs in 100 [SOBA v2](https://github.com/stevewongv/InstanceShadowDetection) photographs, with the same held-out alternating six-row bands. The camera silhouette provides a centered thickness interval at every pixel proportional to distance from the outline. Sweep each interval horizontally at two scales. Compare these approximate light-facing projections with the camera mask and convex hull. Fit shear, scale and bending on visible training bands only. Select by training overlap.

| Model | Mean held-out IoU |
|---|---:|
| Camera | .311 |
| Thin extrusion | .333 |
| Thick extrusion | .319 |
| Convex hull | .352 |
| Training-band winner | .356 |

Selection beat the hull in 71 pairs, lost in 52 and tied in 90. The small gain is insufficient evidence for replacing the hull. These are projection hypotheses evaluated using annotated shadows and associations. No light-view ground-truth mesh was available.

## 4 · Physical controls and remaining gap

Use all 21 [Middlebury 2006 stereo scenes](https://vision.middlebury.edu/stereo/data/scenes2006/), third-size views 1 and 5, exposure 2 under three lights. Reference disparity is divided by three. Unknown disparities are filled for the transform only, with 96.6% mean valid coverage after cropping. Source credit goes to D. Scharstein and C. Pal, [Learning conditional random fields for stereo](https://www.cs.middlebury.edu/~schar/papers/LearnCRFstereo_cvpr07.pdf), CVPR 2007. See also the [dataset citation instructions](https://vision.middlebury.edu/stereo/data/).

Two tests used the physical photographs.

* Independently match horizontal illumination-ratio transitions across the rectified views with signed gradients, normalized patch correlation, reciprocal matches and an ambiguity check. Of 10,347 unique tracks on valid reference pixels, 81.5% fell within two disparity pixels. Ordinary intensity edges gave 91.1% across 34,863 tracks. Lighting changes include shading and reflections. There are no labels certifying which transitions are cast shadows.
* Estimate disparity separately under each light with OpenCV StereoSGBM, take the median and fill missing values. Crop the 96-pixel matcher margin. Natural uses the first light's left RGB frame in linear space. The reference disparity enters only scoring and the comparison gallery. Full-scale split error averaged 29.1% versus 99.8% for Natural alone. The broad shape came from stereo. Restricting median disparity to illumination boundaries with inter-light agreement sampled 1.16% of the image. Gaussian interpolation gave 89.4% broad error versus 47.4% for the same number of randomly distributed agreeing samples. Spatial coverage matters.

These physical controls validate fusion and cross-view tracking. They do not validate the calibrated cast-shadow inversion end to end. We lacked a measured receiver with registered light-view silhouettes, known caster distances and independent ground truth. A future capture should pair one unshadowed relief frame with isolated and merged projections over a measured target, lock exposure and camera, and record the light-facing silhouettes. Include a blank painted control.

## Replay and files

Run in the Relief checkout with the native ComfyUI bridge built, OpenCV 4.12, NumPy, Pillow, Torch and pycocotools. The preceding curve lab generates templates.npz. Place the [third-size two-view, three-illumination, three-exposure archives](https://vision.middlebury.edu/stereo/data/scenes2006/ThirdSize/zip-2views/) in zig-out/physical, naming each SCENE.zip. The source archives are excluded from the results.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=zig-out/fused
python3 bench/light_facing.py zig-out/multi/SOBA.zip "$D"
python3 bench/observability.py zig-out/curved/templates.npz "$D"
python3 bench/physical_fusion.py zig-out/physical "$D"
python3 bench/physical_tracks.py zig-out/physical "$D"
PYTHONPATH=bench python3 -m unittest test_scale_fusion
```

In the sample bundle, split.npy is the centered floating-point field. Split16 is its full-range grayscale encoding. Split and matched are separate 8-bit exports, each with a spectral preview. Guided examples use estimated light. Support NPZ files hold height, slope and bending risk sampled every fourth pixel, full-resolution distance to traces, the estimate, reference and raw Natural. In the CSVs, mode split preserves full amplitude, matched optimizes display, balanced uses an RMS cap and gated uses risk or stereo agreement. In physical.csv the agreement column gives sample coverage for the two sparse controls. In micro.csv 0 denotes true azimuth, 1 auto and 2 flipped. In guidance.csv angle refers to the estimated azimuth in both rows. Results remain experimental.
