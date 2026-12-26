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

## B4 · Correspondence across an interruption

Can an estimated surface supply depth corrections to another surface
across an intervening region? Hold the four-sweep B3 cut fixed, including
its labels and model classes. The new pass changes only the depth output.
The baseline reproduced every B3 per-view geometry score exactly.

### Operator

For normalized distance prior D and clipped surface fit F, take one
synchronous weighted average of residuals R = F − D. Use a self-weight
of four and the eight adjacent pixels. For a long edge the endpoints
must have distinct owner IDs and the midpoint must belong to a third
owner. This is a cheap interruption test. It cannot prove that the regions
are disconnected elsewhere or that the intervening owner is closer.

Sample eight compass directions at steps u, 2u and 4u, where
u = max(4, 2 floor(min(width,height)/64)). Even steps put the midpoint
on a pixel. Each endpoint checks at most 32 neighbors including local
sites, with constant scratch space and a separate output plane.

    w_ij = max(0, 1 − ((D_i − D_j)/0.10)²
                     − mean((sqrt(RGB_i) − sqrt(RGB_j))²)/0.15²)²
    output_i = clip(D_i + (4 R_i + sum w_ij R_j) / (4 + sum w_ij), 0, 1)

RGB inputs are linear. The local control omits all long edges. Shrink
keeps their weights but sets incoming long-edge residuals to zero.
Linked transfers the residuals. Comparing linked with shrink isolates
the contribution of distant values at identical support and normalization.

### Paired measurements

| 312 rendered views | B3 | Local | Shrink | Linked |
|---|---:|---:|---:|---:|
| Global correlation | .73444 | .73674 | .73687 | .73657 |
| Facial Laplacian correlation | .12544 | .13451 | .13598 | .13482 |
| Fine residual correlation | .01585 | .01535 | .01564 | .01675 |
| Fine residual RMSE, renderer-equivalent mm | 1.344 | .921 | .904 | .909 |

At least one long edge reached 3.85% of full-frame pixels on average.
Fine correlation gained .00111 over shrink (paired 95% interval +.00044
to +.00181), while error rose .00511 equivalent mm (+.00398 to +.00630).
Global correlation fell .00030 against shrink. These are exploratory
10,000-draw bootstrap intervals grouped by 92 identities.

The zero-detail check predicts zero for the two-pixel Gaussian high-pass
component only. Its mean error equals the mean per-view RMS of the target
signal, .218 equivalent mm. It beat linked on all 312 views. This
comparison says nothing about whole-head depth. The drop in error from
B3 mostly reflects local artifact suppression. Distant values contribute
too little to justify enabling this by default.

On 284 references, mean long-edge support was 23.33%. Mean absolute
distance disagreement after resizing to 75% and bilinearly restoring the
estimated map was .030740 for B3, .030740 local, .030668 shrink and
.030659 linked. The linked minus local interval was −.000090 to −.000073
over images. Resize agreement is a stability check only. Ownership scores
are invariant by construction.

### Controlled ambiguity

Two identical-looking tilted panels flank a vertical occluder in a 256 px
square. Supply a correction of +.04 on the left, zero on the right.
Evaluate the first 16 columns of the right panel under two hidden targets,
+.04 and −.04 relative to the same prior. All solver inputs stay identical.
At an 8 px gap the linked MAE drops from .0400 to .0324 for continuation
and rises to .0476 for the opposite target. At a 32 px gap no sample
reaches the other panel. This isolates transfer with supplied fits and
labels, independent of segmentation. Appearance alone cannot resolve
these two worlds. A next experiment should require independent structural
support for a link and measure abstention on ambiguous pairs.

### Reproduce

Use the B3 environment and a new output folder. The references run
also writes panels.csv. The summary includes local, shrink and linked
contrasts. In ReliefOwnership set shading to 0.25, transport to zero,
reassign_passes to 4, and correspondence to off (default), local, shrink
or linked. Rebuild the Python node and shared library together.

```sh
zig build comfy -Doptimize=ReleaseFast
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/correspondence.py refs "$ROOT" "$BASELINE" "$OUT/refs.csv"
python3 bench/correspondence.py heads "$HEADS" "$AUDIT" "$OUT/heads.csv"
python3 bench/boundary_stats.py "$OUT"
```

## B5 and B6 · Structural prediction and anchored feedback

Can surface models screen the cross-gap transfers in B4? Does updating
the underlying ownership and light estimate help beyond running a second
pass without shapes? All comparisons start from shading 0.25, transport
off and four reassignment sweeps. The B4 linked baseline reproduced the
earlier geometry and resize scores on every input.

### B5 · Competing shapes

Fit a separate height function to the **input distance prior** for each
owner. Map pixel centers into the owner bounding box in [−1,1]². With
P = (1,x,y), s = x²+y² and positive part [·]₊, compare nine fixed-axis
families of basis functions.

| Profile | Basis |
|---|---|
| Plane | P |
| Two intersecting planes, two orientations | P plus abs(x) or abs(y) |
| Cylindrical arc, two orientations | P plus √[1−x²]₊ or √[1−y²]₊ |
| Ellipsoidal cap | P plus √[1−s]₊ |
| Radial profile with tilt | P plus s and s² |
| Bilateral profile | 1, y, x², y², x²y |
| Quadratic height field | P plus x², xy and y² |

These are normalized depth graphs. The center, axes and footprint are
fixed by the bounding box. There is no free 3D rotation or semantic
classification. The fitted coefficients and shape labels are distinct
from the underlying cut's constant, plane and quadratic model codes.

Skip owners smaller than 64 pixels or narrower than six pixels on either
axis. Subsample deterministically by hashing pixel indices, targeting
1,536 samples per large owner. Reserve 4×4 blocks whose block coordinates
sum to a multiple of four for validation (up to 512 sites). Require 32
training and 12 validation samples. Solve ridge least squares with diagonal
1e−6. Minimize validation SSE + 0.0001 per coefficient. Require validation
RMSE below .03. This checks prediction of the available prior, which can
itself be wrong. Validation blocks are used for model selection.

* Gate retains a B4 long edge only when both owners qualify and each
  predicts the opposite endpoint's prior within .03. Local edges stay intact.
* Primitive (B5) then mixes in 25% of the owner's predicted depth at
  pixels within .06 of the original prior. Ownership stays unchanged.

### B6 · One feedback update

Let D be the original prior and Z the B5 result. Re-run the joint solver
on 0.75D + 0.25Z, including tree construction, the existing illumination
search, pruning and reassignment. Refit the primitives for the new labels
against D and apply B5 again using D as the anchor. Repeat is the same
schedule with B4 linked in place of B5 at both steps. This is one bounded
alternating update. It carries forward the existing regional reflectance
elimination and ambiguity fallback. It provides no convergence guarantee
or explicit reflectance map.

### Results

| Mean | B4 | Gate | B5 | Repeat | B6 |
|---|---:|---:|---:|---:|---:|
| Global head depth correlation | .73657 | .73676 | .73618 | .74054 | .73966 |
| Facial Laplacian correlation | .13482 | .13430 | .13752 | .13184 | .13916 |
| Fine residual correlation | .01675 | .01527 | .01497 | .01606 | .01594 |
| Fine RMSE, equivalent mm | .9086 | .9184 | .9020 | .8876 | .8892 |
| Internal jumps separated | 3.89% | 3.89% | 3.89% | 3.48% | 3.56% |
| Best-owner head IoU | 50.23% | 50.23% | 50.23% | 50.78% | 50.71% |
| Original reference triplets | 25/60 | 25/60 | 25/60 | 24/60 | 25/60 |
| Reference resize MAE | .03066 | .03072 | .02995 | .03019 | .02949 |
| Reference resize ARI | .4050 | .4050 | .4050 | .4031 | .4035 |

B6 gained .00309 global correlation over B4 (paired 95% interval
+.00207 to +.00410). Repeat gained .00397. Against Repeat, B6 lost
.00088 global correlation (−.00160 to −.00021), gained .00731 Laplacian
correlation (+.00206 to +.01357), and reduced resize MAE by .00069
(.00056 to .00083). The Laplacian interval against B4 includes zero.
Fine detail remains weak. Predicting zero fine residual still scores
.218 equivalent mm. B6 separated fewer large internal jumps than B4.
Resize MAE measures consistency, with no dense reference truth.

These are exploratory paired percentile intervals from 10,000 resamples
of 92 identities (312 views) or 284 reference images. No correction for
multiple comparisons. Only B5 preserves counts against B4 by design.

### Which transfers survived?

B5 kept 7.29% of directed long edges on renders and 21.83% on references.
The mean fraction of full-frame pixels reached fell from 3.85% to .33%
and from 23.33% to 6.70% respectively. Of 2,505 accepted head-region
fits, 1,677 were quadratic height fields. Counts include background.

A post hoc audit fitted an affine depth calibration on B4 local inside
each renderer mask and froze it across methods. For 267,174 foreground
pixels where Gate differed from local by more than 1e−6, pooled absolute
error in normalized nearness went from .037353 local to .037273 linked
to .037261 gated. At 2,801,816 pixels where linked changed the answer
and Gate left it within tolerance, local scored .050687 versus .050848
linked. Differences are small, these outcome-defined subsets are
descriptive and pixels are correlated. They cannot certify individual
links. The identical-input ambiguity from B4 remains.

### Use and reproduction

Rebuild the node and native library together. In ReliefOwnership select
correspondence linked, gate, primitive, repeat or joint for columns in
table order. The default stays off. Use the same B3 environment on each
host. Run the pixel audit on the renderer host and collect both main
CSVs in one fresh folder before summarizing.

```sh
zig build comfy -Doptimize=ReleaseFast
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/structure.py refs "$ROOT" "$BASELINE" "$OUT/refs.csv" --probes "$PROBES"
python3 bench/structure.py heads "$HEADS" "$AUDIT" "$OUT/heads.csv"
python3 bench/structure_audit.py "$HEADS" "$OUT/heads.csv" "$OUT/pixels.csv"
python3 bench/boundary_stats.py "$OUT"
python3 bench/structure_plot.py "$OUT"
```
