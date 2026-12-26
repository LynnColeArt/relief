# Ownership research notebook

## B1 and B2 · When should transport influence ownership?

Starting point [boundary transport](boundary-transport.md), commit 071ee61.
The original operator affected both the available subtrees and the cost of
keeping them together. If early commitment explains the failures, applying
transport only during pruning should preserve more correct groupings.

### Design

For each edge let S be the original merge score and M the interpolated
transport multiplier. Sort by S or MS. Independently choose S or MS in
the squared barrier used for pruning. Keep the direct depth-jump penalty,
initial segmentation and lighting search unchanged. A different merge order
can still change region averages and the inferred light.

For B2, compare two complete partitions at fixed pruning policy. Both
candidates use the same initial connected labels. One has standard order,
the other transported order. Select the smaller value of

    1000 mean((fitted_distance − prior)²) / sigma²
       + constant_count + 2.2 plane_count + 4.5 quadratic_count

Ties favor standard order. This compares returned maps without charging
tree-specific merge history. It measures fidelity to an estimated prior,
which can itself be wrong. Only scoring uses target masks and triplets.
The choice applies to the whole image. No local recombination occurs.

### Measurements

Same inputs as the earlier study. Baseline and full transport reproduced
the earlier per-image metrics exactly. The independent Python selector
and Zig competition agreed on labels, kinds, fitted depth, statistics and
lighting for all 312 renders and 852 reference-derived inputs (original,
resized and with an inserted object). Both reference passes use 512-pixel
maximum side before constructing the variants.

| Policy | Head IoU | Depth r | Insert IoU | Original triplets | Resize ARI |
|---|---:|---:|---:|---:|---:|
| Baseline | 50.33% | .72704 | 31.30% | 24/60 | .4041 |
| Construction only | 50.98% | .72637 | 31.54% | 21/60 | .3998 |
| Pruning only | 50.45% | .72714 | 32.28% | 24/60 | .3999 |
| Both | 50.98% | .72635 | 32.93% | 21/60 | .3909 |
| Choose order, standard pruning | 52.23% | .72741 | 31.48% | 20/60 | .3939 |
| Choose order, transport pruning | 52.36% | .72747 | 32.88% | 20/60 | .3880 |

IoU measures the best single region against a rendered silhouette or
synthetic object. Depth r compares negative fitted distance with renderer
nearness inside the silhouette. Triplets and resize stability measure
original images. The references lack dense ground truth.

* **B1.** Deferral preserved the baseline triplet count. Construction
  alone reproduced the loss of three correct triplets. No single placement
  clearly improved head grouping.
* **B2.** With transport pruning the selector chose transported order on
  174/312 heads and 219/284 original references. Head IoU improved on 100
  views, fell on 67 and tied on 145 against baseline. Mean gain was 2.02
  percentage points (95% interval +1.03 to +3.02), or 1.38 points over
  both stages (+0.74 to +2.05). Depth correlation changed by +.00043
  (−.00077 to +.00165). Whole-head grouping and facial geometry are
  different outcomes.
* **Countercheck.** A post hoc rule choosing fewer owners from the same
  two candidates, preferring standard order on ties, scored 52.71% head
  IoU. The fit selector minus this control was −0.35 points (−1.22 to
  +0.43). The test does not establish any benefit from fitting over a
  simple preference for fewer patches.
* **Transfer.** Competition with transport pruning gained 1.58 points
  on inserted objects, while cross-mask leakage rose from .165% to .312%.
  Original resize ARI fell .0161 (−.0271 to −.0055). The earlier uniform
  attenuation control still leads on insertions at 34.93%. Leave transport
  disabled by default.

Intervals use 10,000 paired bootstrap draws by 92 identities or 284
backgrounds. They are exploratory, without multiple-comparison correction.
The same images informed development. Next test continuity within the
rendered mesh and separation at true occlusions at matched region counts,
then evaluate on fresh identities before changing defaults.

### Use and reproduce

Set ReliefOwnership transport to 1 and transport_stage to compete to try
the last row. Use shading 0.25 for this comparison. The default stage
both preserves existing workflows. The native selector runs two sequential
tree solves after a shared segmentation and adds nine bytes per pixel for
alternate outputs. Zero transport or at most two leaves needs one solve.
The standard-pruning selector is a benchmark control only.

Use the same private manifests and native build as the
[original experiment](boundary-transport.md#reproduce). Collect both CSVs
in a fresh output folder. The stats tool recognizes staged columns.

```sh
zig build comfy -Doptimize=ReleaseFast
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/boundary.py refs "$ROOT" "$BASELINE" "$OUT/refs.csv" --probes "$PROBES" --stages
python3 bench/boundary.py heads "$HEADS" "$AUDIT" "$OUT/heads.csv" --stages
python3 bench/boundary_stats.py "$OUT"
```

CSV prefixes in table order are base, order, prune, both, pick and defer.
The fewer column is head-only because original reference owner counts
cannot be used to select a partition of a different, composited image.

## B3 · Geometry-driven boundary reassignment

Can a fixed set of fitted surfaces explain the image better by changing
which pixels they own? Start from the joint baseline with shading 0.25
and transport off. Compare zero, one and four sweeps. All prior baseline
measurements reproduced exactly. All 312 render inputs and 852 reference
variants retained identical owner and model counts with no empty labels.

### Local optimization

For pixel i, owner k, clamped fitted distance F and input prior D, minimize

    ((F_k(i) − D_i) / sigma)² − sum over cardinal neighbors j owned by k of
        boundary / (1 + ||sqrt(RGB_i) − sqrt(RGB_j)||² / 0.03
                        + ((D_i − D_j) / sigma)²)

Only adjacent owners can gain a pixel. The source must have a remaining
cardinal neighbor and exactly one connected arc of its own pixels around
the eight-site ring. This provides a four-connected detour and preserves
singleton owners. Moves must lower the cost by more than 1e−10. With
fixed models each move decreases the sum of unary errors plus the affinity
cost of cut edges. Reverse scan direction on alternate passes and stop
after a pass without changes. Work is linear in pixels per pass with
constant extra storage. With competing trees, each cut is refined before
selection. Matched counts apply within a given tree.

The initial implementation increased mean head/background leakage from
0.0024% to 0.2416% and lowered global depth correlation to .72163. We
then froze the owner covering strictly more than half of the frame perimeter,
if any. It can neither gain nor lose pixels. This returned leakage to
0.0024% on average. A large foreground subject can also own the perimeter.
The guard was developed on these images, so these comparisons are exploratory.

### Geometry measurements

Reproject the original mesh at floating-point precision using the existing
multiscale renderer check. Require exact agreement after quantizing to the
stored depth image. Evaluate horizontal and vertical foreground neighbors.
A smooth pair differs in depth by at most one projected pixel pitch.
Contrast edges have RMS square-root RGB difference above .04. A jump of
at least 10 mm is an internal occlusion proxy, potentially including
steep surfaces. No mask, pose or mesh is supplied to reassignment.

| Mean over 312 renders | Original | One sweep | Four sweeps |
|---|---:|---:|---:|
| Smooth pairs split | 1.554% | 1.339% | 1.139% |
| Smooth high-contrast pairs split | 11.641% | 11.613% | 10.485% |
| Large internal jumps separated | 0.803% | 2.032% | 3.894% |
| Whole-head depth correlation | .72713 | .73518 | .73444 |
| Facial Laplacian correlation | .0901 | .1203 | .1254 |
| Fine facial residual correlation | .0061 | .0151 | .0159 |
| Fine residual RMSE, renderer-equivalent mm | 1.872 | 1.536 | 1.344 |
| Best single region IoU | 50.33% | 50.82% | 50.23% |

The facial region follows the multiscale study, excluding the rim and
steep slopes. Compare the Laplacian of Gaussian at sigma 4 px as a
curvature proxy and the residual from Gaussian smoothing at sigma 2 px
as fine detail. RMSE uses the renderer scale on both normalized fields.
Relief does not estimate absolute physical scale. These measures include
mesh tessellation artifacts.

Four sweeps reduced smooth splits in 311 views and improved global depth
correlation in 259. Paired 95% intervals over 92 identities were −0.435
to −0.395 percentage points for smooth splits, +.00615 to +.00845 for
global correlation and −0.595 to −0.463 renderer-equivalent mm for residual
RMSE. The low fine correlation and missed jumps limit the claim to cleaner
boundaries and modest depth gains. A useful control for future work is to
compare residual RMSE against a depth field with zero local detail.

Original reference triplets improved from 24 to 25 of 60 after four sweeps.
Mean resize ARI went from .40409 to .40501. Inserted-object IoU stayed at
31.30%. There is little evidence of a general photographic advantage.

### Reproduce

Use the B1 commands with `--reassign` in place of `--stages` for both
datasets and a fresh folder. The head run also requires the original
mesh, identity coefficients and renderer modules used by multiscale_heads.
The same stats command generates paired contrasts. In ComfyUI use
ReliefOwnership with `reassign_passes` from 0 (default) to 16. Try one
sweep for whole-head depth or four for local smoothing. The previous C
entry points retain zero sweeps.
