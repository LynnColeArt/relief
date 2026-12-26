# Joint head pose, light and surface refinement

The [workflow](../comfy/pose.json) connects Portrait and Surface Ownership
to Head Pose. Use a single matte head against a smooth backdrop. The first
output is refined grayscale depth (white near), the second a spectral
preview and the third the registered surface before local deformation.
The status displays the selected angles in degrees and image-right,
image-down light components relative to the camera component.

## Prior and scope

This experimental model requires example geometry. It uses no neural
network. Supply a private pose.npy next to the node's __init__.py. The
repository contains no head data. Each float32 row is a Zig
`reconstruction.pose.Template` in field order, with yaw, pitch and roll
followed by two 128² row-major planes of coverage and nearness in [0,1].
Depth span equals the width of the square template. Angles only identify
the selected template. They do not enter its score.

The benchmark builder averages 48 training identities for each of 12
camera poses, using area pooling and coverage-normalized Gaussian smoothing
(σ 1.4 template pixels). It records their IDs in a sidecar and the benchmark
rejects overlap with evaluation identities. Keep generated templates local.
The pose vocabulary, framing, materials and mesh family match the renderer.
These measurements do not establish continuous pose estimation or transfer
to photographs, hair, expression changes or arbitrary scenes.

## Solver

1. Match the centroid and square root of foreground area to estimate
   translation and isotropic scale. Rank by fuzzy silhouette IoU. Keep at
   most three candidates with overlap ≥0.65.
2. Resample their nearness bilinearly, scale relief in proportion to image
   size, and blend into the previous distance near uncertain boundaries.
   Preserve background. Fit each candidate's ambient term, positive gain
   and direction on the [65-light grid](multiscale.md).
3. For each supported pose, perform 12 coarse surface iterations. Low-pass
   the displacement and keep 55%. Repeat light competition using the new
   normals. Score by IoU plus the mean of the initial and updated intensity
   correlations. Both fits require r ≥0.2 and gain ≥0.005.
4. Refine the winner at the remaining finer spacings down to one pixel.
   At 512² the three spacings are 4, 2 and 1. If no candidate qualifies,
   both distance outputs retain the supplied prior and the report is null.

## Paired development results

The same 312 synthetic views of 92 identities use the previous
[face region, signed Gaussian residuals and depth units](multiscale.md).
The middle column isolates the selected registered geometry, which already
uses image information for selection. The comparison measures incremental
deformation conditional on that selection.

| Median metric | Previous multiscale | Registered | Refined |
|---|---:|---:|---:|
| All views, whole depth r | .797 | .951 | .952 |
| All views, face σ4 r | .291 | .579 | .724 |
| All views, face σ2 r | .301 | .358 | .620 |
| All views, face σ4 RMS error (mm) | .578 | .481 | .407 |
| −30° yaw, face σ4 r | .040 | .663 | .717 |
| −30° yaw, face σ2 r | .152 | .411 | .597 |
| −30° yaw, face σ4 RMS error (mm) | .614 | .455 | .401 |

At −30°, all 31 views improved in σ4 correlation, including all ten
previously negative cases. Mean paired change +.626 (95% identity bootstrap
+.532 to +.713). RMS error improved in 29/31. Across all views 300/312
improved in σ4 correlation and negative scores fell from 19 to zero.
The signed update correlated with the missing σ4 detail at median r .562
overall and .503 at −30°. This compares the predicted correction against
truth minus registered geometry, with the same high pass applied to both.

The first pose vote matched all three angles in 285/312 views, the final
vote in 283/312. Of four switches one corrected the pose and three lost it,
including two −30° views that moved to −45°. Combining rigid and deformed
scores after inspecting these errors did not change the winners. Final yaw
alone matched 308/312 and 28/31 respectively. The lone v10 view regressed
from .713 to .633. Positive r can coexist with local sign errors.

Relighting the 31 rotated heads from four cardinal directions gives 124
additional observations of those same identities. Median face σ4 r was
.266, .610 and .701 respectively, with 115 wins over previous multiscale
and 119 over registered geometry. Light azimuth matched exactly in 114,
and missed by one grid interval in ten.

## Reproduce

Use the original renderer environment and audit described in the
[multiscale benchmark](multiscale.md). Run from the repository root.

```sh
zig build comfy -Doptimize=ReleaseFast
mkdir -p zig-out/private
python3 bench/pose_bank.py "$HEADS/data/flame-comfy-dns-1000-v2" zig-out/private/pose.npy
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/pose_heads.py "$HEADS" "$AUDIT" zig-out/private/pose.npy zig-out/private/heads.csv
python3 bench/pose_stats.py zig-out/private/heads.csv
```
