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
