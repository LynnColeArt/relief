# Joint lighting and surface ownership

Use the [experimental workflow](../comfy/joint.json) with an RGB image.
It runs Scene Ordering and then Surface Ownership with shading strength
0.25, automatic azimuth and 45° light slant. The two saved images show
white-near fitted depth and model classes. Amber indicates quadratic, teal
planar and slate constant. The status output reports the lighting decision.
A model class alone cannot confirm the underlying shape.

Existing [ownership](ownership.md) calls default to zero shading. Set
lighting to manual for a known source. Azimuth increases clockwise from
image right, so upper left is −135°. Slant is measured from the view axis.
The Zig interface uses radians for azimuth and the tangent of the slant
angle. The latter is a lighting ratio, separate from the strength of the
photometric loss.

## Method

Pass `.shading = .{ .strength = 0.25, .azimuth = null, .slant = 1 }`
to reconstruction.ownership.solve. The legacy bridge entry point remains
available. The new relief_joint_ownership ABI also returns a lighting
status code and an angle in radians.

The latent geometry is a quadratic distance graph z on centered image
coordinates in [-1,1]. Let p and q denote its derivatives scaled to a
common pixel pitch. For light ratios (u,v), put t = up + vq. Up to an
additive constant, a diffuse surface under orthographic projection gives

    log I = log albedo + log(1 + t) − ½ log(1 + p² + q²).

The solver approximates the shading term to second order in slope,

    s = t − ½ (t² + p² + q²).

This polynomial is quadratic in image position. Each starting region
gets its own unknown constant log reflectance. Centering log luminance
and the polynomial basis within that region eliminates the offset.
Center before merging, so the reflectance parameters are identical for
all competing partitions. Accumulate centered Gram matrices and right-hand
sides. They add across regions. Planes and constant surfaces both predict
zero centered shading. The incremental cost relative to those surfaces is

    strength × (〈s,s〉 − 2〈s,log I〉)

inside the existing normalized squared-error term. Six damped Gauss–Newton
iterations with backtracking start from the depth-only quadratic. Tree
pruning then compares this fit with simpler models and independent children.
The fit is local. Steep slopes, shadows, specularity, painted gradients,
ambient illumination and misestimated camera scale can all invalidate it.

Clipped and dark pixels are excluded. Reject insufficient support, high
chromatic variance, very weak or extreme log contrast and poorly explained
gradients. Also reject patches whose raw intensity fits an affine paint
ramp to within 0.003 RMS in linear [0,1] units. These gates are heuristics
and may suppress real shallow geometry.

Automatic mode estimates a dominant axis from weighted regional gradients.
It scores the same hierarchy under both signs with a shared global light.
When costs differ by less than 0.5 normalized cost units, the solver returns
the geometry-only cut. This threshold is heuristic. Unsupported light also
falls back. A flat prior can leave curvature sign exactly ambiguous. An
incorrect signed prior may make the wrong sign appear decisive.

## Reproduction

Build with `zig build comfy -Doptimize=ReleaseFast`. Use fresh output paths.
ROOT, BASELINE and PROBES are the inputs to [ownership](ownership.md).
HEADS and AUDIT are the paths from the [heads experiment](portrait.md).

```sh
python3 bench/joint.py "$ROOT" "$BASELINE" "$OUT" --probes "$PROBES"
python3 bench/joint_heads.py "$HEADS" "$AUDIT" "$OUT/heads.csv"
```

Open index.html for the local review. Keep reference images out of Git.
The following are development results for this corpus and configuration.

| 284 original images | Geometry | Automatic |
|---|---:|---:|
| Selected quadratic regions | 8 | 311 |
| Mean image fraction assigned quadratic | 0.37% | 5.82% |
| Correct annotated triplets | 23/60 | 24/60 |
| Mean resize adjusted Rand index | 0.3960 | 0.4041 |
| Mean best-region IoU on separate synthetic foreground overlays | 0.3066 | 0.3130 |

Lighting was inferred for 96 originals, ambiguous for 163 and unsupported
for 25. Only reference 47 gained a correct triplet. Some curved fits
landed on backgrounds. The 284 originals lack verified physical depth.

The synthetic renderer uses the full diffuse law, four curved shapes,
three amplitudes and twelve directions. Entries below are mean absolute
normalized distance error across the 144 curved cases, including abstentions.

| Input prior | Geometry | Automatic | Known light |
|---|---:|---:|---:|
| Flat | 0.03925 | 0.03925 | 0.03487 |
| Quarter-amplitude truth | 0.02976 | 0.02820 | 0.02652 |
| Scene Ordering | 0.06217 | 0.06199 | 0.05872 |

The quarter-amplitude test explicitly supplies the correct sign. The flat
input controls (48 images including stripes, texture and affine gradients)
remained flat. With Scene Ordering as input, mean control error rose from
0.03346 to 0.03364 under automatic lighting.

On 312 previously used synthetic head renders from 92 identities, with
Portrait Depth as input, median within-mask Pearson correlation rose from
0.71984 to 0.72299. The paired mean gain was 0.00392. A 10,000-draw
identity-cluster bootstrap gave a percentile interval of [0.00234, 0.00548].
The corresponding mean high-pass correlation change was 0.00102 with
interval [−0.00159, 0.00361]. The residual uses a four-pixel Gaussian
at 512 px and excludes a 16-pixel silhouette band. This comparison uses
quantized reference depth and does not establish fine facial recovery.
