# G46–G49 · Internal relief and mountain asymmetry

The synthetic controls support a narrow result. With stable side lighting the direction and relative strength of shading changes along internal features predicted which flank was fuller. Reversing a calibrated light helped recover winding channels without carving a fixed painted pattern. The single-light model earned no automatic changes on the eight real photographs. Production behavior stays unchanged.

## G46 · Discover crests and drainage candidates

Use the [directional interior](volume.md) before compositing sky. Fit a dominant light by least squares against its normals. [Link](../bench/ridge_lab.py) horizontal brightness gradients that persist at two scales into vertically extended components. A crest under light from the right should have a positive horizontal brightness change. Reverse that assignment under light from the left. Tracks are candidates for lateral curvature. A bright edge alone does not establish a watershed.

On [known winding channels](ridges/streams.csv) an inferred channel fell within five pixels of the center on 91% of visible rows under one side light and 92% under its reverse. Coverage dropped to 55% with patterned albedo. Each result averages three channel tracks over 12 profiles. Coverage allows extra detections. Visible means at least one point in the tolerance band is inside the scoring mask.

[Project gravity](../bench/ridge_flow.py) onto the tangent plane of an orthographic front with image rows increasing downward. For normalized depth scaled by image height the projected paths satisfy

```text
dx/dy = -zx zy / (1 + zx²)
```

Integrate with midpoint steps from 33 positions on a common row 12 pixels below the lowest silhouette point. Score horizontal deviation from paths on the true front. This tests local slope and downhill direction over the lower face. It omits pooling, erosion and any terrain hidden behind the front.

## G47 · Estimate asymmetric volume

[Controls](../bench/ridge_controls.py) vary the exponent, horizontal and vertical smoothing of 12 profiles. Multiply each front by 1 + sx for normalized horizontal coordinate x in [−1, 1] and s in {−.4, 0, .4}. All three versions share the same outline. The estimator searches 13 values of s from −.6 to .6. It scores correlation of broad brightness and correlation of its derivative at the candidate lines. These cues share pixels. The fit uses 20% broad and 80% line evidence. Three preliminary profiles (seed 472) informed the weighting and acceptance thresholds. The [216 scored trials](ridges/controls.csv) use seed 8361.

| Single side light, either direction | Shape error | Flank imbalance error | Curvature error × 1000 | Path error, px |
|---|---:|---:|---:|---:|
| Skyline alone | .662 | 18.7% | .343 | 3.59 |
| Broad brightness | .350 | 9.7% | .262 | 1.85 |
| Lines alone | .059 | .3% | .191 | .86 |
| Guarded combination | .171 | 4.7% | .220 | .97 |

Medians across 48 asymmetric clean side-light trials, including abstentions. Line evidence alone did best here. The guard accepted 46, all with the correct direction. For shape scoring, equalize integrated depth over the visible interior at least 14 px from the skyline. Divide residual spread by true spread. Imbalance is the absolute error in right-minus-left volume divided by total volume. Curvature error uses the [G42 residual Hessian](volume.md). For [path scoring](ridges/flow.csv), calibrate total depth over the traversed rows. These use reference scale for evaluation. No absolute volume follows from one view.

The solver and simulator share a family of lateral deformations. The experiment does not show recovery of unconstrained topography. It also explains how a line can be correctly located but still distort the estimate when the model lacks a narrow channel.

## G48 · Surface ownership and narrow channels

The [foreground test](../bench/ridge_ownership.py) checks for sustained green relative to blue. It detected the inserted green and warm layers in 12/12 cases each with mean absolute boundary errors of 5.1 and 2.9 px. It missed all 12 neutral layers. [Boundary readings](ridges/ownership.csv) also record spill and lost area. A warm rock face can trigger this rule. Keep it exploratory.

An [initial single-image refinement](../bench/ridge_channels.py) integrated small horizontal shading residuals after fitting a broad front. [Seed 9342](ridges/channels.csv) showed the danger. On gullies, median path error went from 2.61 px to 2.15 px with detail. On paint it went from 2.53 to 3.26 px, and curvature error increased more than thirteenfold. The column called safe records that failed acceptance experiment. Its thresholds admitted all 24 painted trials.

[Paired lighting](../bench/ridge_pair.py) uses the normalized difference of two registered exposures. The lights have the same vertical and frontal components and opposite horizontal components. With fixed multiplicative reflectance, division by the sum cancels the shared factor up to clipping and quantization. The solver knows the synthetic light vectors, ambient level and exposure. It iterates the broad tilt three times, integrates only excess horizontal slope, removes low-frequency drift and tapers the residual near the boundary.

Adding every residual raised curvature error on smooth surfaces in [development](ridges/pair.csv). We allowed detail only if the 97th percentile of the absolute high-pass horizontal derivative of the ratio exceeded .0095. This threshold depends on image size and lighting. Freeze it for [seed 33067](ridges/confirmed.csv), 12 fresh profiles with each tilt direction and five treatments.

| Treatment | Detail admitted | Shape error before → after | Path error before → after, px | Curvature error before → after × 1000 |
|---|---:|---:|---:|---:|
| Smooth | 0/24 | .654 → .058 | 3.67 → .84 | .450 → .327 |
| Winding gullies | 24/24 | .656 → .063 | 4.06 → .81 | 1.623 → .979 |
| Fixed paint | 0/24 | .654 → .058 | 3.67 → .84 | .450 → .327 |
| Changed paint | 0/24 | .654 → .436 | 3.67 → 2.50 | .450 → .360 |
| Repeated light | 0/24 | .654 → .654 | 3.67 → 3.67 | .450 → .450 |

These paired trials use the continuous interior and a common interior volume calibration for shape and paths. With gullies the broad paired fit alone scored 1.79 px and .001595 curvature error. Adding detail improved both. A change in paint still biased the broad fit even when the detail rule abstained. No paired real lighting captures were available.

## G49 · Abstention and transfer

Require adequate sky and terrain, lateral illumination, persistent features, a convincing correlation gain and agreement on the direction of tilt. All 72 neutral trials and all asymmetric frontal, painted, split-light and narrow-gully trials retained the baseline. This deliberately sacrifices usable cases, including some frontal views.

[Eight original views](volume.md) supplied no trusted asymmetric correction. [Fit records](ridges/photos.csv) include additional foreground-masked fits. Banff lacked sky. The Tre Cime foreground hypothesis left too little support. [Photo probes](../bench/ridge_photos.py) used 21 new ComfyUI outputs from 15 jobs with the same seeds, text and empty latents as G42. They tested forced changes or a separate foreground on five scenes. The original photos stayed outside the generator. Forced tilt produced spurious folds at Grindelwald. A separate foreground helped recover water at Moraine Lake but also created a wall at Watzmann. Visual changes cannot validate metric geometry.

A useful next test would keep the camera and materials fixed and measure a real relief under two known lights, then vary misregistration, cast shadows, channel width and surface markings. Require a separate test of material stability before allowing broad tilt across changing exposures.

## Reproduce

Use the [G42 environment and source names](volume.md). Point the isolated server input directory at RUN/run. The photo command can run without the server argument. No neural dependencies enter the estimator.

```sh
RUN=zig-out/g46
D=$RUN/stats
mkdir -p "$D" "$RUN/run"
python bench/ridge_controls.py "$D/controls.csv"
python bench/ridge_flow.py "$D"
python bench/ridge_ownership.py "$D"
python bench/ridge_channels.py "$D/channels.csv"
python bench/ridge_pair.py "$D/pair.csv" --seed 16327
python bench/ridge_pair.py "$D/confirmed.csv"
python bench/ridge_photos.py zig-out/g42/src "$RUN" --server http://127.0.0.1:8194
python -m unittest discover -s bench
```

The development pair file predates the selection rule. Replaying it now also emits selection columns.
