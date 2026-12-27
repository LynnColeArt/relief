# S2 · Recovering a surface from cast shadows

**Fit the illumination and the surface together.** An inaccurate light estimate can make a flat surface look bent. The strongest receiver measurements here come from straight shadow traces. Three-caster silhouettes also carry useful geometry, even when the lighting estimate starts coarse.

## Receiver discovery

### Three casters under unknown lighting

Take 48 layouts from the multiple-shadow lab. For each, render a flat version and a second version with a hidden horizontal bend drawn from rows 40–86 and a vertical stretch drawn from 1.45–2.35. Only the merged shadow footprint and the object masks cross the inference boundary in the first two conditions. The flat footprint for the same lighting is supplied only in the reference control.

| Projection model | Detected bends / 48 | Within five rows / 48 | False bends / 48 flat | Exact overlap recall | Exact overlap precision |
|---|---:|---:|---:|---:|---:|
| Coarse | 41 | 17 | 24 | 38.2% | 61.3% |
| Locally refined | 45 | 33 | 8 | 75.2% | 83.7% |
| Known flat templates | 45 | 45 | 0 | 96.2% | 96.8% |

The refined fit gets 140/144 dominant links on bent scenes. Across detected bends, median location error falls from six to three rows and median absolute stretch error from 0.444 to 0.125. With reference templates these fall to one row and 0.063. Exact overlap requires the complete set of owners at a pixel. Recall divides by all 25,340 true shared pixels and precision by all shared claims. The cutouts are synthetic and the fitted family includes the generating warp. Vertical stretch is an image deformation, not a measured 3D angle.

Search 49 shared shear and scale combinations. For each, compare a flat receiver to 205 combinations of seam row and stretch. Precompute the intersection and visible area for every source/target row pair, then gather and sum the rows of each candidate warp. Refine the best flat and best unrestricted projections in 0.1 increments. Require a union IoU gain of 0.035 before accepting a bend. The same threshold applies across all conditions. The ownership sheet shows the first three seeds, each flat then bent.

### How much actual shape is observable?

A second test uses an orthographic camera looking down on a surface

`z(x,y) = s max(0, h + t(x − 144) − y)`.

Here h is the center seam row, t is the image slope of that seam and s is receiver rise per vertical image pixel. A directional light casts shadows from parallel elevated straight bars. Projecting back to the bars gives the shadow coordinate `x + q z`, where q is lateral displacement per height unit. The shadow track slope on the raised face is `r = q s / (1 + q s t)`. The fitted breakpoints locate the seam. The slope change gives `q s = r / (1 − r t)`.

**One image determines the product q s.** Halving q and doubling s gives identical images in the regression test. Light calibration is required to turn the product into height in the chosen coordinate system. This model assumes a fixed camera, known direction of the shadow family, one planar fold, a flat reference side and a known search strip per bar. It infers the intercepts and bend location from intensity alone. It does not use a supplied shadow mask.

Fit a continuous broken line in each of the first three strips. Reject merged or missing rows, low improvement, poor residuals and inconsistent breakpoints. Hold out the fourth strip entirely. Report a flat estimate on abstention so difficult cases contribute to height error.

| 64 scenes each | Bend accepted | Within five rows | Confirmed after changing light | Full height MAE |
|---|---:|---:|---:|---:|
| Flat | 0 | — | 0 | 0 |
| Strong bend | 64 | 64 | 64 | 0.112 |
| Weak bend | 25 | 17 | 15 | 0.467 |
| Strong bend with dark markings | 24 | 24 | 7 | 2.405 |
| Painted copy on flat ground | 64 | — | 0 | 3.795 |

Strong bends have median seam error 0.60 pixels and median image angle error 0.44°. Calibrated height MAE on the withheld strip is 0.154 pixel units. Over the full frame, assuming q = 1 raises MAE to 0.542. Always predicting a flat receiver gives 3.793. These are synthetic coordinate units, with no metric scale inferred from photographs.

The painted observations deliberately duplicate the first strong-bend images. A second light reduces q by 0.25 and shifts the baseline 12 pixels. Require consistent inferred seam, tilt and calibrated rise, plus the expected motion. Stationary paint fails that test. The second exposure costs substantial coverage under clutter. This is a controlled falsification test, with no claim that single-image paint detection is solved.

## Shadow versus material

Use 126 multi-object photographs from the [SOBA v2 release](https://github.com/stevewongv/InstanceShadowDetection) with supplied object silhouettes, resized to 192 pixels maximum side. Targets are annotated shadow pixels outside the silhouettes. Unlabeled areas count as negatives, even if they contain other shadows. This measures agreement with the annotated footprint. Only the painted controls have certain material labels.

| Proposal | Precision | Recall | Mean mask IoU | Dominant links / 584 |
|---|---:|---:|---:|---:|
| Local darkness | 12.6% | 80.8% | .161 | 414 |
| Darkness near fitted projections | 15.6% | 36.9% | .166 | 382 |
| Local intensity ratio near projections | 16.5% | 34.3% | .161 | 374 |
| Cross-fitted random forest | 78.0% | 51.8% | .417 | 421 |

The forest uses grayscale intensity, contrast, variance and local ratios at three scales plus distance to silhouettes and approximate contacts. It uses 28 trees, depth up to 11, and 900 sampled receiver pixels per training image. Split the development images into five folds by image ID modulo five. Each photograph is scored by a model trained on the other folds. This is supervised analysis on a previously inspected validation set, with no separate final test set. There is no trained model in the product.

Cleaner masks gained only seven links. The score requires the correct caster to have uniquely the most assigned pixels within a reference layer. Missing a small shadow entirely can cost a link, while spilling outside a shadow hurts mask precision much more than this link score.

## Competing visibility explanations

For each of the eight best projections by union IoU, predict the complete owner set at every pixel. Give each model weight proportional to exp(IoU / 0.05). Rank sets by accumulated weight. For the synthetic visibility comparison the fold row is supplied to isolate the voting effect. The translated pairs reuse measured SOBA masks under controlled translation. The experiment uses merged footprints in both cases.

| True overlap pixels | Best projection | Weighted first choice | Correct set among first two |
|---|---:|---:|---:|
| 26,483 on 48 folded scenes | 32.6% | 32.2% | 60.2% |
| 2,737 on 23 translated pairs | 6.8% | 6.3% | 24.4% |

The second choice retains useful hypotheses but needs independent evidence to select one. A top-two hit requires positive support for the correct set. It is an upper bound on a future selector. The vote share is uncalibrated. Among translated shared pixels where a set exceeds 90% support, 1,626 of 1,695 winners are wrong. Many models share the same bias.

## Implications for Relief

Retain a flat alternative whenever illumination and receiver shape trade off. Carry multiple candidate ownership sets into later checks. Use a second observed light or a separately measured receiver cue to verify a surface change. A useful next physical experiment would place straight bars over a flat board and a hinged board with measured angles, then repeat under two light positions and with a painted imitation. Record a flat template under each light. Ground-truth photographs of this kind were unavailable. No production map changes or diffusion generations were made.

## Replay

Run from the Relief checkout with NumPy, OpenCV with ml (tested with opencv-python-headless 4.12.0.88), Pillow, DejaVu Sans and pycocotools. Nearest-neighbor rasterization varies slightly with OpenCV version. All reported numbers use 4.12.0. The existing regression suites also use Torch. Use the same SOBA_v2.zip as the multi-shadow lab.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/shadow_discovery.py zig-out/discovery
python3 bench/shadow_evidence.py zig-out/multi/SOBA.zip zig-out/discovery
PYTHONPATH=bench python3 -m unittest test_shadow_discovery test_multi_shadow test_receiver_lab test_light_lab test_orientation
```

In bars.csv, estimated is the center row and zero denotes abstention. In cutouts.csv unknown denotes the coarse fit. Ignore sampled seam coordinates on flat scenes. In visibility.csv top2 and certainty counts describe the ensemble and repeat across both methods. Pool counts once per method. In material.csv average IoU across scenes and pool hits, claimed and reference across pixels.
