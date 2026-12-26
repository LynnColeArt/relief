# Experimental scene ordering

Build with `zig build comfy -Doptimize=ReleaseFast`. Install the complete
ComfyUI-Relief directory in custom_nodes, restart ComfyUI, load the
[workflow](../comfy/scene.json) and select your own image.

**Relief • Scene Ordering** returns white-near grayscale, a spectral preview,
the white-near region prior and a status string. Start at 512 pixels.
Lower merge_scale for finer regions. Set vertical to zero to remove the
assumption that lower regions are closer. Uniform gray then means no net
evidence. Compare the result with region_prior before trusting the ordering.
Use Portrait Depth for a single subject on a smooth background.

## Native API and method

Call `reconstruction.scene.solve(allocator, w, h, rgb, options, labels, distance, prior)`.
Input is row-major linear RGB in [0,1]. Supply disjoint contiguous planes of
w × h elements, u32 for dense region IDs and f32 for both distances (zero
near). Report counts regions, accepted junctions and junctions whose front
fails to outrank both rear regions.

1. Sort four-connected RGB transitions by bucketed RMS contrast after a
   square-root transfer. Merge components when the cost is at most each
   component's internal cost plus scale divided by area. Absorb undersized
   components along inexpensive edges. This produces one connected-region
   partition per scale. Color boundaries can split objects or merge them.
2. At triple junctions, trace square perimeters at radii r and 2r, with
   r = max(3, floor(shorter side / 100)). Require three contiguous arcs
   and the same half-perimeter owner and rear labels on both rings.
   The continuing contour votes for the front surface. A painted T can
   produce the same vote. Four-way crossings are ignored.
3. Each junction contributes two directed front-to-back edges. Estimate
   nearness s by minimizing the following quadratic on the unit box.

   ```
   sum_edges (s_front - s_back - 0.16)^2
     + 0.5 sum_regions degree_i (s_i - b_i)^2
   b_i = 0.5 + vertical * (centroid_y_i / (height - 1) - 0.5)
   ```

   Use 24 damped Jacobi sweeps. Isolated regions keep b. The 0.16 gap is
   a heuristic. Absolute distance, slanted planes and within-region
   curvature are outside this model. A conflict count of zero cannot
   certify geometry. Work and scratch storage scale linearly with pixels
   for fixed iteration count.

## Reproduction

Use a fresh output directory and a baseline from bench/references.py.
The optional pairs CSV has columns name,pair,near_x,near_y,far_x,far_y.
Coordinates are fractions in [0,1) after orientation correction.

```sh
python3 bench/test_scene.py
python3 bench/scene.py "$ROOT" "$BASELINE" "$OUT" --pairs "$PAIRS"
```

The gallery amplifies junction-only color contrast fourfold. All measured
margins use unamplified 16-bit nearness and 7 × 7 patch medians. A gap
within ±0.02 is unresolved. Checks, checks-prior and checks-isolated CSVs
evaluate the combined solver, region prior and zero-vertical solve.

On 284 private references, 259 images yielded at least one accepted
junction. Of 2,371 junctions, 51 conflicted with the combined ordering.
Median region count was 270. The nine exploratory pairs gave eight correct
orders with either the region prior or the combined solver. On six additional
same-row pairs the prior ordered one correctly, the combined solver three.
Both reversed one. These small, manually selected checks are for development.
They provide no estimate of general image accuracy.

## Optional upright facade refinement

Connect a white-on-black `facade_mask` to Scene Ordering. Choose a single
upright wall with visible parallel courses or repeated ledges viewed by an
approximately level camera. Exclude sky, balconies, foreground objects and
other walls. The mask is thresholded at 0.5 and its bounding box must fit
within 1024 × 1024 at processing resolution. Empty masks and dimensions
under 24 pixels yield insufficient evidence. Without a mask the existing
scene solve is unchanged.

The Zig API exposes `reconstruction.facade.solve` for a crop and
`reconstruction.facade.refine` for a masked, in-place scene update. Both use
linear RGB. Coordinates x and y are relative to the crop center in units
of crop width, positive right and down. A gradient-guided Hough transform
proposes segments. For rows y = m x + b, consensus fitting estimates
m = k b + c. The vanishing point is (-1/k, -c/k). Assuming verticals stay
parallel and the plane is upright, its inverse depth relative to the center
is 1 + k x. Positive k places the right edge nearer. This ratio cannot
determine the absolute scale of the wall in the surrounding scene.

At least four supported lines and sufficient intercept spread are required.
Near-parallel lines and strong opposing fits can cause abstention. These are
heuristics. Painted patterns and unrelated lines can yield false fits. Check
the status output. For an accepted fit the scene map sets the mean nearness
and the slope is capped to stay in range. The operation replaces detail
inside the mask with one plane and may introduce seams. Unselected pixels
and the region_prior output stay unchanged. Other statuses leave the entire
map unchanged. Neither automatic plane selection nor ground estimation is
implemented here.

Run `python3 bench/facade.py` after building the native bridge. This tests
eight signed slopes and a front-facing control across ten randomized offsets
and noise realizations each. On these synthetic grids all 80 tilted cases
had the right sign, median absolute k error 0.00482, and all ten controls
abstained. The benchmark assumes the solver's camera model. Real photographs
still require independent geometry to measure accuracy.

## Automatic Architecture experiment

The [automatic workflow](../comfy/architecture.json) connects Scene Ordering
to a separate refinement node. Supply the original RGB and white-near
grayscale depth at matching framing, 48–1024 pixels per depth dimension.
Leave the upstream facade mask disconnected. Preview the selection output
before relying on the result. It reports a blend weight, not a probability
or an object mask. Zero weight preserves the original depth.

Use `reconstruction.architecture.refine` in Zig with linear RGB, in-place
zero-near distance, a disjoint f32 selection plane and detail in [0,0.15].
A global fit, four three-quarter crops and nine half-size crops propose
planes. Convert their line families to full-frame coordinates. For crop
width Wc, frame width W and crop center displacement (dx,dy) in pixels,

```
den = Wc - k_crop dx
k = k_crop W / den
c = (c_crop Wc - k_crop dy) / den
```

Each fit needs six inliers. Require four agreeing windows across at least
two scales and reject equally strong opposite signs. Project edge pixels
onto the center column using the proposed convergence. Count distinct
horizontal bins supporting each row and look for sustained vertical traces.
Smooth a 24 × 24 weight field, requiring mean support of at least 0.25.
The weighted scene mean anchors the plane. This handles one dominant
family only. Crop agreement and local edges cannot establish that two pixels
belong to the same wall. False positives can blur across occlusions.

Detail is off by default. At 0.045 the optional correction adds bounded
local scene contrast (55%) and directional shading relief weighted by
support (45%). Texture and paint can produce spurious relief. This setting
is experimental and has no demonstrated facial or architectural detail
accuracy. The unmasked scene and manual mask modes remain available.

### Reproduction

After building the bridge, run the following. The optional reference
arguments use the original image folder and the output directory of
bench/references.py. Use a new output directory.

```sh
python3 bench/architecture.py "$OUT" --references "$ROOT" "$BASELINE"
```

The 90 synthetic planes use the same camera model as the estimator,
with target zero-near distance 0.5 (1 - k x). Mean absolute error across
all cases including abstentions was 0.17936 before refinement, 0.05917
with the plane and 0.05987 with detail at 0.045. Of 80 tilted planes, 79
had the correct sign and one was skipped. All ten front-facing controls
were skipped. These flat targets test texture leakage, not detail recovery.

On 284 private original images resized to at most 512 px, seven triggered
refinement. Selections included a comic and server racks. One street facade
triggered only after JPEG re-encoding. The thresholds were developed on
these examples. There is no independent accuracy estimate for real scenes.
