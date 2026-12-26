# Surface ownership experiment

Use the [ComfyUI workflow](../comfy/ownership.json) after installing the whole
ComfyUI-Relief package. Select an RGB image. Scene Ordering supplies the
white-near depth. Surface Ownership returns fitted depth, a unique color per
owner, a model preview, spectral depth and counts. Owner colors have no
depth meaning and do not track identities between frames. Model colors
are slate for constant, teal for plane and amber for quadratic.

Keep merge_scale equal to Scene Ordering to start with the same regions.
At fixed scale the tree can remove boundaries but cannot create missing
ones. Reduce scale if neighboring objects already share a starting region.
Raise boundary to penalize merges across visible edges. Lower sigma to
retain smaller changes in estimated depth. A large sigma encourages broad
surfaces that may cross real boundaries. Inspect owners before using
fitted depth. These fits can remove fine detail.

## Library

Call `reconstruction.ownership.solve(allocator, w, h, rgb, depth, options,
ids, kinds, fit)`. Linear RGB and normalized zero-near distance are read
only. Supply contiguous disjoint output planes of u32 IDs, u8 model codes
(0, 1, 2) and f32 distance. IDs are dense from zero. The report includes
leaf and owner counts, counts by model and a vertical prior fallback flag.
Set scene_vertical to match the input Scene Ordering strength (default
0.65), or null for independent depth. The ComfyUI workflow assumes the
default strength. The node expects matching framing and batches with
depth dimensions of 48–1024 pixels per side.

1. Segment linear RGB into four-connected leaves. Construct a region
   adjacency graph from horizontal and vertical pixel neighbors.
2. Each round sorts contacts by mean edge contrast, mean color difference,
   depth difference and mean absolute boundary jump. Match disjoint pairs
   in that order. Contract pairs and combine repeated contacts. This yields
   a binary tree of connected regions. Its topology is greedy.
3. Accumulate normal equations in float64 for the basis
   `[1, x, y, x², xy, y²]` with both axes in [-1,1]. Add moments on
   merge. One regularized Cholesky factorization yields three nested fits.
4. For each node choose the least costly of the three models or the
   combined optimal cuts of its two children. This comparison is exact
   for the constructed tree. For N image pixels, the model score is

   ```
   1000 / (N sigma²) × (squared residual sum + ridge)
     + complexity + sum of internal merge penalties
   ```

   Complexity costs are 1, 2.2 and 4.5. Ridge weights are 0 for the
   intercept, 0.05 for linear and 0.2 for quadratic coefficients. Each
   merge costs boundary × (edge score / 0.30)² + (jump / 0.20)².
   These are heuristics. Parameter counts and penalties govern whether
   two surfaces compete successfully against a single fit.
5. A full-frame plane that reproduces Scene Ordering's vertical ramp
   within sigma at every corner supplies no independent evidence of
   shared ownership. When multiple leaves collapse this way, rescore
   the tree with constants only. This safeguard can also reject a real
   plane with the same orientation. It does not detect local leakage.
6. Propagate the selected cut to leaves and evaluate the winning surface
   at each pixel. The output is clipped to the normalized range.

## Benchmark

Run from the repository root after `zig build comfy -Doptimize=ReleaseFast`.

```sh
python3 bench/ownership.py "$ROOT" "$BASELINE" "$OUT" --probes "$PROBES"
```

BASELINE is a references.py output with results.csv. ROOT holds the original
images. OUT must be new. Optional probes CSV columns are id, ax, ay, bx,
by, cx, cy as percentages from the oriented image's upper left. Use the
same baseline IDs. A and B should lie on one continuous surface and C
on another. The benchmark uses exact points. Partial selections, ambiguous
surfaces and small shifts near edges can affect these judgments.

Open index.html locally. Mean colors show the extent of grouping. Owner
IDs show exact assignments. The third view compares input depth, model
classes and fitted depth. Keep all source images and local results private.

The three methods share the same input and initial segmentation. The
constant-only comparison uses the same hierarchy with planes and curves
disabled. The full fit also uses the vertical fallback described above.

- On originals, adjusted Rand index compares the segmentation with that
  at 75% linear size, using nearest label sampling back to native size.
  Higher values indicate greater repeatability. This says nothing about
  whether either map identifies a physical object.
- In a separate pass each original serves as the background for an
  opaque analytic silhouette with variable position, orientation, shape
  and painted bands. No depth or mask is supplied to the solver. Score
  the single owner with highest intersection over union against the
  known silhouette. This oracle score measures fragmentation and leakage,
  not the ability to choose a target automatically.
- The private probe set and development images informed algorithm choices.
  They are diagnostic examples, not held-out estimates of general accuracy.

## Development results

The original 284 references, resized to a maximum of 512 pixels, yielded
the following comparisons. The 60 triplets comprise 36 initial probes and
24 follow-up probes. The vertical safeguard was added after inspecting the
development outputs. No complete physical labels exist for these images.

| Measure | Initial | Constant tree | Full tree |
|---|---:|---:|---:|
| Median group count | 270 | 63 | 37 |
| A and B together | 8/60 | 15/60 | 25/60 |
| A and C apart | 60/60 | 60/60 | 58/60 |
| Both correct | 8/60 | 15/60 | 23/60 |
| Mean synthetic silhouette IoU | 0.1854 | 0.2925 | 0.3066 |
| Mean resize adjusted Rand index | 0.5846 | 0.5216 | 0.3960 |

Full-tree IoU beat the initial regions on 161 backgrounds, tied on 114 and
declined on nine. Only nine of the 284 scores improved over the constant
tree. Most of the mean IoU gain came from grouping itself. The more flexible
models reduced resize repeatability. The vertical safeguard fired 13 times.
Of 10,988 selected surfaces, 9,555 were constant, 1,425 planar and eight
quadratic. The piecewise constant input favors flat patches. This experiment
does not establish recovery of curvature in photographs.
