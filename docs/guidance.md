# Artist guidance • C1–C6

Start with an **affine correction** inside an artist-selected surface if preserving
curvature matters. Try Gaussian edits for local reshaping. All stages are opt-in
Zig modules under `relief.reconstruction`. Existing solvers and Comfy workflows
are unchanged. Neither the viewer nor the private evaluation data is needed
by a library consumer.

## C1 • Native contract

```zig
const g = relief.reconstruction.guidance;
const report = try g.solve(allocator, width, height, distance, .{
    .foreground = subject,
    .ownership = ids,
    .cuts = cuts,
    .anchors = clicks,
    .occlusions = relations,
    .model = .affine,
    .radius = 36,
}, edited, .{
    .variance = variance,
    .residual = conflicts,
    .ordering = order_support,
});
const next = try g.suggest(variance, importance);
```

[guidance.zig](../src/solver/guidance.zig) uses contiguous row-major planes.
Distances, masks and selection weights are f32 in [0,1], **zero near**. Invert
a white-near map on import and export. All destinations must be disjoint.
Input and output memory belongs to the caller. Recompute from the original
prior and the current list of constraints after every edit.

* Each constraint field is optional. Foreground coverage ≥ 0.5 is active.
  u32 IDs must be smaller than pixel count for ordering. A u8 cut plane
  uses bit 0 for the right edge and bit 1 for the lower edge. Clicks
  propagate within four-connected components of one active owner. Distances
  are Euclidean inside each component. A partial cut that leaves another
  path around it will not fully isolate the two sides.
* Up to 64 Anchor records have integer x,y and normalized depth. Positive
  weights up to 1000 control softness. Radius is in pixels, at least one.
  At click sites X fit the residual d = target − prior by Cholesky on
  A = K(X,X) + diag(0.01 / weight). Add kᵀ A⁻¹ d to the prior and clip.
  The default Gaussian kernel is exp(−‖x−x′‖² / (2 radius²)). The affine
  kernel is 1 + uᵀu′ with u the image-centered position divided by radius.
  Cross-component covariances vanish. Affine increments have zero second
  differences inside a connected, unclipped surface. A lone click cannot
  determine a plane and can make the result worse.
* Occlusion records specify nearer and farther IDs, a normalized gap and a
  positive weight up to 1000. The second stage shifts **active owner means**,
  including disconnected pieces with the same ID. It penalizes squared
  offsets with stiffness 1 + 100 Σ click weights per owner, plus squared
  positive gap violations weighted by 100 times the relation weight.
  Up to 48 dual coordinate sweeps precede clipping and remeasurement.
  Contradictions and clipping can leave errors. Read max_anchor_error
  and max_gap_error. This sequential fit does not guarantee exact equalities.
* For N pixels, A clicks and E relations the worst-case work is
  O(N A² + A³ + N + 48 E). The component pass uses two u32 planes.
  The order pass uses storage proportional to the largest ID plus E.
  Compact IDs and restrict the working canvas for interactive use.

## C2 • Displaying uncertainty

[Evidence](../src/solver/evidence.zig) accepts linear RGB, a distance prior,
coverage, four output planes and an optional corrected linear RGB image.
It fits a diffuse light and exposure using the existing multiscale estimator.

| Plane | Meaning |
|---|---|
| residual | Absolute intensity disagreement in square-root luminance. Inspect only for an accepted fit and supported stencil. |
| observability | Local sensitivity of diffuse intensity to slope, attenuated by fit correlation. A single light still leaves a direction ambiguous. |
| membership | Coverage certainty attenuated by disagreement with nearby coverage. This measures the mask, independent of owner IDs. |
| ambiguity | Maximum of local chromatic evidence and scaled photometric error. Shadows and geometry errors can both raise it. |
| guidance.variance | Remaining edit variance 1 − kᵀ A⁻¹ k / K(x,x), zero outside the mask. Computed before ordinal changes. |
| guidance.residual | Maximum absolute click mismatch or positive owner gap shortfall after clipping. |
| guidance.ordering | Relation weight support attenuated by unresolved gap error. Zero for owners with no supplied relationship. |

These are diagnostics, without probability calibration. When evidence.solve
returns refined=false the light fit failed and residual and observability are
zero. A zero residual then gives no evidence of accuracy.

## C3 • Nonperiodic material

The optional corrected image interpolates between measured luminance and
a mask-normalized local estimate in square-root space. The gate uses changes
in red and blue fractions of total RGB against a radius-four neighborhood,
attenuated at silhouettes and dark pixels. A single multiplier preserves
chromatic ratios until clipping. No stripe model or reference geometry enters
the correction. Feed the result into reconstruction, keep the original for display.

We added synthetic colored spots, elongated brush texture and neutral shadows
to frontal renders, holding the original estimated mask fixed. A failure means
fine residual RMSE at least as large as predicting zero residual. Results on
50 development and 75 separate validation identities follow.

| Material | Development failures | Validation failures | Validation fine r |
|---|---:|---:|---:|
| Spots | 32 → 2 | 45 → 3 | .162 → .271 |
| Brush | 20 → 2 | 33 → 1 | .202 → .302 |
| Shadow | 4 → 3 | 4 → 3 | .295 → .314 |

No new colored-texture failures. Each shadow trial fixed two and introduced
one. Small changes can switch downstream hypotheses. The gate has no direct
way to disambiguate neutral shadows. RGB error increased on the colored
tests and brush luminance error barely changed. These are gains in geometry
under synthetic perturbations. They do not establish recovery of true albedo,
performance on hair or freckles, or accuracy on photographs.

## C4 • Facial profiles

[Features](../src/solver/features.zig) adds explicit signed elliptical Gaussian
profiles with pixel centers, horizontal and vertical standard deviations and
normalized projection toward the camera. It accepts arbitrary landmarks.
A fixed seven-profile nose, socket, cheek and lip layout reduced frontal
validation RMSE from 11.23 to 10.56 mm. Across poses it increased error from
11.95 to 12.29 mm and fine failures from 23 to 117. Do not apply it by default.
A second control using known camera angles to position eight approximate
landmarks reached 8.68 mm with local edits. It receives extra pose information.

## C5 • Scene ordering

[Enclosure](../src/solver/enclosure.zig) tests both axes of every region run
for a larger owner returning on either side, allowing short intervening gaps.
It advances enclosed regions in proportion to supported run length, tempered
by contrary evidence. Start with scene.solve using vertical=0. Complexity is
linear in pixels for the five fixed gap tests.

Across 284 mixed references the mean supported pixel fraction was 60.4%.
Only nine pairs have ordinal annotations. Using a 0.02 threshold on 7×7
median margins, T junctions alone resolved none. Adding enclosure gave
eight ties and one reversal. The existing upright prior ordered eight.
Supplying one true relation between the two center-pixel owners ordered
eight with no vertical prior. The facade pair remained unresolved across
its patches. This measures transfer of the supplied answer into the patch,
not independent prediction. On a separate crop of the sailboat preview,
the sail/sky margin rose from .0007 to .0796 with one relation. That crop
has 212 regions and zero junctions and is not the original Underpaint file.
Keep enclosure experimental.

## C6 • Choosing samples

Use suggest with importance in [0,1]. The returned flat index maximizes
importance × remaining variance, or null if all scores vanish. Zero the
priority at previous clicks. The policy adapts to their positions, without
using the measured depths to select the next query. The benchmark uses
Gaussian variance to choose the same sites for both correction models.

We simulated exact depth readouts and independent 3 mm standard-deviation
Gaussian perturbations, in renderer coordinates. No human annotations were
collected. Candidates come from a fixed central disk intersecting the
eroded estimated foreground. The face priority uses fixed broad targets
near the center, eyes, cheeks and mouth. The evidence priority uses
(1 − observability + 0.5 ambiguity) × membership, normalized to unit range.
Four random sequences per view use the same candidate pool. The portrait
layout assumes centered 512 px renders. No automatic landmark detection.

All methods start from the [material](material.md) baseline. Evaluate a 192²
central crop, excluding the union of all sampled sites from the same facial
interior for every method. Scores are per-view means in renderer-equivalent
mm without alignment. Shape removes the mean error per view. Fine r compares
signed residuals after subtracting a σ=2 Gaussian blur. Nearby pixels remain
in the blur stencil. These trials measure geometric error, not posterior entropy.

| Validation method | Clicks | RMSE | Shape | Fine r | Fine failures / 359 |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 11.95 | 11.32 | .359 | 23 |
| Face priority, local | 3 | 9.38 | 7.94 | .348 | 28 |
| Face priority, local | 5 | 8.05 | 7.17 | .347 | 30 |
| Random, local | 5 | 9.22 | 8.44 | .348 | 28.25 |
| Face priority, plane | 8 | 8.16 | 7.80 | .359 | 23 |
| Same, noisy | 8 | 8.45 | 8.00 | .359 | 23 |
| Random, plane | 8 | 9.94 | 9.00 | .359 | 23 |
| Evidence, local | 8 | 7.37 | 7.14 | .333 | 36 |
| Evidence, local, noisy | 8 | 7.67 | 7.37 | .330 | 39 |

On 312 development views (92 identities), eight face-prioritized plane edits
improved 292 views and reduced RMSE from 12.04 to 8.27 mm. On 359 validation
views (99 disjoint identities) they improved 338. At −30° yaw, mean error fell
from 15.69 to 8.15 mm across 38 validation views. The validation reduction
versus no clicks was 3.78 mm, paired 95% percentile interval [3.48,4.09].
Against eight random plane edits the reduction was 1.78 mm [1.65,1.90].
Intervals use 10,000 draws of whole identities. Radius 36 and weight .12
followed development trials at 24 and 48 px. The affine comparison was
added after inspecting the local results. Treat the comparisons as exploratory.
Local face-prioritized edits worsened from 8.05 at five to 8.75 at eight.
A larger click count does not guarantee a better fit.

## Reproduction

Use the private data and environment of the material benchmark. HEAD_CSV
is the previous 312-row heads table. VALID_CSV has a key column with all
validation entries from geometry/review.jsonl. REFS contains results.csv and
pairs.csv. BOAT is the side-by-side RGB and palette preview. The Python
scripts drive tests only. The shared test ABI trusts internal buffer sizes.

```sh
zig build test
zig build comfy -Doptimize=ReleaseFast
zig build-lib -dynamic -OReleaseFast --dep relief -Mroot=bench/guided.zig -Mrelief=src/root.zig -femit-bin=zig-out/guided.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p zig-out/dev zig-out/validation
python3 bench/guided_cache.py "$HEADS" "$HEAD_CSV" zig-out/dev
python3 bench/guided_cache.py "$HEADS" "$VALID_CSV" zig-out/validation
python3 bench/guided.py zig-out/planedev zig-out/dev 36 0.12
python3 bench/guided.py zig-out/planeval zig-out/validation 36 0.12
python3 bench/guided_stats.py zig-out/planedev.csv zig-out/planeval.csv > zig-out/summary.csv
python3 bench/guided.py texture zig-out/dev
mv texture.csv zig-out/texture.csv
python3 bench/guided.py texture zig-out/validation
mv texture.csv zig-out/validation-texture.csv
python3 bench/guided_scene.py "$ROOT" "$REFS" zig-out "$BOAT"
zig build-exe -target wasm32-freestanding -OReleaseSmall -fno-entry -rdynamic --dep relief -Mroot=bench/guidance/viewer.zig -Mrelief=src/root.zig -femit-bin=zig-out/guidance.wasm
python3 bench/guidance/render.py zig-out
```

Open zig-out/index.html locally. Keep the generated crops and viewer private.
