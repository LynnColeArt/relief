# Bidirectional boundary transport

An experimental extension of [joint ownership](joint.md), motivated by the
[facing-edge measurements](looking-glass-transport.md). It uses linear RGB
and the supplied distance map. There are no weights or neural dependencies.

Set `ownership.Options.transport` or the optional ReliefOwnership widget to
a value from 0 (default, original solver) to 1 (full effect). Rebuild the
node and native library together. The old C entry points still select zero.
Only the ownership pass changes. The initial segmentation stays fixed.

## Operator

On each horizontal or vertical adjacency between different leaves, sample
four equally spaced values L, A, B, R centered on the interface. Use
spacings 1, 3 and 7 pixels with as many parallel profiles as the spacing.
Clip the strip along the tangent and skip incomplete normal profiles.
Compute on normalized distance and square root of linear Rec.709 luminance.

Let u = A − L, d = B − A, v = R − B. The forward and reverse predictions
have errors d − u and d − v when expressed along the same axis. Separate

* odd residual o = d − (u + v)/2
* even residual e = (v − u)/2

Project o onto the interval between 0 and d to obtain p. This prevents a
step visible only to an outer sample from fabricating evidence at the center.
Without this guard a six-stripe test split two planes into four owners.

    support = p / (noise + |p| + |e| + (|u| + |v|)/2)
    Z, Y = abs(mean(support over all valid profiles))
    multiplier = 0.2 + 1.8 Z (0.75 + 0.25 Y)

Noise floors are 0.025 and 0.04 respectively. Each valid profile has equal
weight. Opposing responses cancel before rectification. Brightness can
reinforce a depth step. A pure paint edge receives the minimum multiplier.
An empty stencil gives 1. These constants are heuristic.

Average multipliers along each shared interface and interpolate from 1
by the transport strength. Multiply the existing score before both greedy
merge ordering and the quadratic color barrier. Preserve the independent
depth-jump penalty. Coalescing sums the adjustments and edge lengths so
each original adjacency counts once. Sampling work is bounded by 11
four-point profiles per crossing, skipped at zero. One additional f64 per
edge stores the accumulated adjustment.

## Paired experiment

Hold lighting strength at 0.25 and use the same prior within each comparison.
The uniform control multiplies the color barrier by 0.2 squared, setting
boundary to 0.012. It preserves the original ordering. This tests whether
broadly weakening the penalty suffices. It is not an exact match in owner count.

| Measure | Joint | Uniform | Transport | Paired 95% interval for transport minus joint |
|---|---:|---:|---:|---:|
| Original references, both triplet conditions | 24/60 | 23/60 | 21/60 | −15 to +5 pp |
| Original references, mean owners | 39.34 | 33.33 | 33.27 | −7.75 to −4.50 |
| Original references, resize ARI | .4041 | .3953 | .3909 | −.0250 to −.0018 |
| Inserted object, mean best-owner IoU | 31.30% | 34.93% | 32.93% | +0.62 to +2.70 pp |
| Inserted object, cross-mask leakage | 0.165% | 0.237% | 0.359% | +0.11 to +0.28 pp |
| Rendered silhouette, mean best-owner IoU | 50.33% | 50.45% | 50.98% | −0.55 to +1.83 pp |
| Rendered silhouette, within-mask retention | 34.27% | 34.45% | 35.03% | −0.40 to +1.92 pp |
| Rendered head, mean depth correlation | .7270 | .7272 | .7263 | −.0025 to +.0011 |

The 284 references lack dense labels. On 60 original triplets A and B
stayed together in 22 cases versus 26 previously, while A and C stayed
apart in 59 versus 58. Resize ARI compares partitions at full and 75%
resolution. Synthetic insertions use the existing striped occluder on every
reference. Transport improved insertion IoU on 48, hurt 43 and tied 193.
Uniform attenuation beat transport by 2.00 points on average.

For the 312 test views, the target is the nonzero red channel of the
renderer depth control. The silhouette measures whole-head grouping.
A valid curved surface can require multiple owners, so this cannot establish
internal facial accuracy. IoU rose in 145 views, fell in 146 and tied in 21.
A few larger gains account for the positive mean. Keep transport opt-in.

IoU selects the single best region using the mask only for scoring.
Retention is the probability that two distinct foreground pixels share an
owner. Leakage is the corresponding probability for a foreground and
background pair. Balanced accuracy averages retention and one minus leakage.
Intervals use 10,000 paired percentile bootstrap draws over references or
92 identities with all their views. These are exploratory, per-metric
intervals. The data were inspected during development. An earlier unclipped
residual passed 27 triplets and averaged 51.67% head IoU but failed the
stripe regression. A useful next ablation would hold the tree fixed and
apply transport only during pruning to isolate ordering effects.

## Reproduce

Run from the repository root with the [ownership](ownership.md) manifest
and probes and the [joint](joint.md) render audit. Use a native release
build on each host. Bring both CSV files into the same output directory.

```sh
zig build comfy -Doptimize=ReleaseFast
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/boundary.py refs "$ROOT" "$BASELINE" "$OUT/refs.csv" --probes "$PROBES"
python3 bench/boundary.py heads "$HEADS" "$AUDIT" "$OUT/heads.csv"
python3 bench/boundary_stats.py "$OUT"
```

The summary reports absolute differences in raw units. Positive changes in
leakage are harmful. The original joint run was reproduced exactly for
reference IoU, ARI, owner counts and head depth correlations.
