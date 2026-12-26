# Foreground repair and periodic reflectance suppression

[Material Portrait](../comfy/material.json) extends the [separated B3 workflow](bands.md).
The existing workflow is unchanged. The example enables both switches for
controlled trials. A newly added Material Portrait node defaults to mask
repair alone. For ordinary photos start there, inspect the subject mask,
and supply one manually for cluttered scenes. Explicit masks bypass repair.
Use linear_image with **linear** encoding for both Ownership and Multiscale.
The corrected image is an intermediate for reconstruction.

## Image evidence

The [Zig pass](../src/solver/material.zig) takes linear RGB and a soft mask
in [0,1]. Use separate input and output buffers. The Comfy node estimates
the initial mask with Portrait, runs this pass, then recomputes the prior
with the revised mask before ownership and separated detail estimation.

* **Backdrop.** Measure RMS distance from the top-left pixel in square-root
  RGB. Both top corner patches (1/12 of each dimension) must stay within
  .012. Roughly 5–80% of pixels must exceed .025. Raise coverage to at
  least the clipped linear ramp between those distances. The reported
  count tracks crossings of .5. A uniform sky above a busy scene can
  cause false additions. This rule cannot remove excess foreground.
* **Pattern.** For luminance Y use half log(max(.002,Y)), subtract the
  mask-normalized radius-six blur and clip to ±.25. Require alpha ≥ .9
  and blurred coverage ≥ .85. A separable transform on the central 100²
  pixels proposes a frequency with 5–20 cycles per window. Refine it on
  1,024–4,096 deterministic subject samples using five shrinking grids.
  For residual s and basis b = (cos, sin) at the candidate frequency,
  use coefficients 2 mean(s b). The predicted component p is their dot
  product with b. Require coefficient norm .045–.30 and at least 64 samples
  per image quadrant. In each quadrant require sum(2sp − p²) ≥ .06 sum(s²).
  Otherwise leave RGB unchanged. On acceptance, multiply linear RGB by
  exp(−2 alpha p) and clip at one. No light, pattern parameters or true
  silhouettes enter the solver.
* The filter treats one coherent multiplicative wave as reflectance.
  Physical corrugations or projected lighting can produce the same evidence.
  Disable it when periodic geometry matters. Freckles, hair and irregular
  pigmentation remain unresolved. Work is linear in image area plus a
  bounded frequency search. The filter uses 12 bytes per pixel of scratch
  plus at most 4,096 sample triples and fixed transform storage.

## Paired experiment

A failure means signed fine-depth RMSE at least as large as predicting
zero detail for that view. Subtract a Gaussian blur (σ = 2 pixels) from
each depth map and score the same interior facial pixels using the mesh.
Fine r is mean per-view Pearson correlation with signed target residuals.
Errors are mean per-view RMSE in renderer-equivalent mm. The baseline
reproduced the previous separated errors and correlations exactly.

50 frontal identities × four cardinal lights (slope .7) × two materials
(uniform or 15% sinusoidal modulation). All four arms use B3 with four
sweeps, shading .25, no transport or correspondence.

| Arm | Failures / 400 | Fixed | New | Fine r | Error | Mask IoU |
|---|---:|---:|---:|---:|---:|---:|
| Original | 64 | 0 | 0 | .2748 | .24476 | .9700 |
| Repair | 32 | 41 | 9 | .2945 | .22242 | .9772 |
| Pattern | 36 | 30 | 2 | .3294 | .23814 | .9700 |
| Both | 9 | 56 | 1 | .3478 | .21501 | .9772 |

Uniform failures went from 33 to 5 and striped failures from 31 to 4.
Worst errors fell from 2.029 to .270 and 1.919 to .974 mm respectively.
Pattern alone had three striped failures. The combination still leaves
a substantial outlier. Global depth correlation rose from .8074 to .8555
overall, slightly below repair alone (.8618).

| Both vs original | Failures | Fixed / new | Fine r | r improved / worse | Error |
|---|---:|---:|---:|---:|---:|
| Relighting, 400 | 64 → 9 | 56 / 1 | .2748 → .3478 | 285 / 115 | .24476 → .21501 |
| Standard, 312 views of 92 identities | 28 → 27 | 6 / 5 | .3427 → .3575 | 177 / 135 | .20136 → .20033 |
| Validation, 300 | 7 → 5 | 4 / 2 | .3167 → .3399 | 175 / 125 | .22026 → .21888 |

Validation uses 75 disjoint frontal identities, lights at 35° and 215°
(slope .55), and a different pattern direction, period, phase and amplitude
(12%). Both arms that enable filtering detected all striped inputs and
skipped uniform ones. On validation stripes alone, pattern suppression
lowered fine r from .3123 to .2793. Repair alone reached .3278 and both
reached .3393. The interaction warrants testing with other backgrounds.

Paired 95% percentile intervals from 10,000 identity bootstrap draws for
the change in fine r were [.0632, .0829], [.0050, .0249] and [.0093, .0371]
in table order. Failure-rate changes in percentage points were
[−17.0, −10.5], [−3.23, +2.08] and [−2.33, +1.00]. Only the original
stress set clearly supports fewer failures. The standard set includes
the original frontal subjects. Avoid pooling these rows as independent.

Among 284 mixed photographic references, seven depth maps changed
(maximum per-image mean absolute change .0700 on the unit scale).
Pattern suppression activated zero times. No photographic depth truth
was available. These results support a controlled experiment only.

## Reproduction

Use the private inputs and environment in [bands](bands.md).
BANDS points to the lean output directory, REFS_CSV to the reference
results manifest. Run the reference step on the host with the photos.

```sh
zig build comfy -Doptimize=ReleaseFast
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$OUT"
for mode in stress heads; do
  python3 bench/material.py "$mode" "$HEADS" "$BANDS/heads.csv" "$OUT/$mode.csv"
done
python3 bench/material.py validation "$HEADS" "$AUDIT/geometry/review.jsonl" "$OUT/validation.csv"
python3 bench/material.py refs "$ROOT" "$REFS_CSV" "$OUT/refs.csv"
python3 bench/material_stats.py "$OUT/stress.csv" "$OUT/heads.csv" "$OUT/validation.csv" > "$OUT/summary.csv"
```
