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
