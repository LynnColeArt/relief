# S2 · Finding fruit arcs and room contacts from RGB

Development run at 9e0e2df on 28 synthetic images. Both detectors see the
same RGB bytes and run on every image. The detector receives no scene name,
camera parameters, surface IDs, depth samples or requested number of fruit.
It tests two specific shape hypotheses. The scoring harness alone sees
the synthetic geometry. All thresholds are exploratory at 512 × 384.

## What transferred from S1

The original basket fits reproduce S1's three radii to the displayed
precision. Mean absolute radius error was 0.099 px and mean center error
0.054 px. We can extract these outlines without a supplied subject mask
in this rendering model. The detector does not determine convexity or
how far forward each fruit sits. The local cap gallery assumes convexity,
zeros all unsupported pixels and scales by the largest detected radius.
Do not feed it to a workflow as a complete basket depth map.

| Basket condition | Direct fits | Final matches |
|---|---:|---:|
| Original, plain, noisy background and relit | 12/12 | 12/12 |
| Same four images after JPEG quality 90 | 1/12 | 12/12 |
| Three new fruit arrangements | 9/9 | 9/9 |
| Two disconnected front fruits given one identical color | 1/3 | 3/3 |
| Permuted RGB channels | 3/3 | 3/3 |
| JPEG quality 60 | 0/3 | 3/3 |
| Grayscale | 0/3 | 0/3 |

Scoring matches detections one-to-one within 5 px for both center and
radius. There were 42 matches among 45 targets and three additional
proposals, all on the flat print. The print carries exactly the same RGB
as the original basket. Its circles are real image features and false
geometry if interpreted as raised surfaces. No room triggered on a basket
and no arc triggered on a corridor. These variations share geometry or
rendering code. They are not independent samples from photographs.

## Room geometry

The room model estimates a vanishing point, four rear boundaries, visible
surface roles and depth relative to the rear plane. The original corridor
gave (255.974, 192.000) against (256, 192). The rear edges missed by
0.433 px on average. Relative depth MAE rose from .00200 with S1's supplied
masks to .00292 from RGB. S2 uses no measured depth to set scale.

| Condition | VP error (px) | Correct surface pixels | Contact recall | Ratio MAE |
|---|---:|---:|---:|---:|
| Original | .026 | 99.94% | 100% | .00292 |
| Moved post | .033 | 99.94% | 100% | .00292 |
| Bare room | .026 | 99.94% | 100% | .00292 |
| Original JPEG 90 | .528 | 99.32% | 78.4% | .00392 |
| Bare JPEG 90 | .487 | 98.64% | 41.6% | .00557 |
| Original JPEG 60 | .790 | 99.12% | 71.8% | .00530 |
| Three shifted cameras | .029–.055 | 99.93–99.95% | 100% | .00050–.00261 |

Eleven of twelve room views yielded a fit. Grayscale was the sole refusal.
The three off-center cameras vary principal point and focal length while
preserving a level, axis-aligned box. Pitch, roll, curved ceilings and
clutter remain open. Contacts count changes in surface label, excluding
the panel. Precision and recall match edges of the same grid orientation
within a one-pixel square neighborhood. A small slope error can shift a
long seam beyond that tolerance. The bare JPEG result is the next regression
case. The panel has its own intersection-over-union score.

## How it works

1. Convert sRGB to linear RGB. Divide each channel by the channel sum
   with a dark floor. Run the existing Zig Scene segmenter on these ratios.
   Pool median colors from up to 24 large regions and assign each pixel
   to its closest retained color. This exploits multiplicative shading.
   Grayscale removes the cue. Repeated materials can merge.
2. For arcs require a dominant border material. Fit circles to midpoints
   of edges shared with that material. Keep direct fits that explain a
   compact, substantially filled patch. For the fallback, take the local
   plurality in a 5 × 5 window and split disconnected material patches
   using Scene. Look up to three grid steps across color fringes and fit
   a consensus of 256 deterministic triples followed by least squares.
   Direct fits have priority. JPEG 90 was used during this development.
3. For rooms, infer wall, ceiling and floor colors from the four borders.
   Estimate wall spans from column support. Identify a tall narrow interior
   color as a possible post. Fit the upper and lower wall boundaries on each
   side with residual rejection. Intersect all four lines by least squares.
   Project the rear side limits onto the fitted lines for the rear rectangle.
4. At each pixel compare the inverse-depth ratios of the five room planes.
   For example the left candidate is (x − vx)/(left − vx), where vx is
   the vanishing point's horizontal coordinate. The rear candidate is one.
   The maximum selects the first surface along the ray. Its reciprocal
   gives Z/Z_back. Place the front-facing post by its floor contact.
   The overlay extends the fitted lines through occlusions for inspection.

## Replay and files

From the Relief root use Zig 0.16, NumPy, PyTorch, Pillow with JPEG support,
and DejaVu Sans regular and bold. Choose a fresh output folder.

```sh
zig build comfy -Doptimize=ReleaseFast
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m unittest discover -s bench -p 'test_s[012].py'
python3 bench/s2.py zig-out/s2-replay
```

The detector is in bench/s2_detect.py. The runner in bench/s2.py renders
inputs, scores results and creates comparison.png. Each folder includes
the exact decoded input, overlay and arrays. White means near in depth.png
and raised in convex.png. Spectral companions use the same scalar fields.
Raw labels are material proposals. Room surfaces use 0 for rear, 1 and 2
for left and right, 3 and 4 for ceiling and floor, and 5 for panel.
fits.json records [material ID, x, y, radius] for arcs and [left, right,
top, bottom] for rear bounds. Empty score fields mean unavailable.
Diffusion generation and real photographic transfer remain untested.

## Next decisions

* Use the bare JPEG to compare joint contact fitting with independent
  boundary fits. Track seam displacement as well as region accuracy.
* Test an independent luminance-edge path on grayscale and touching
  same-color objects. Preserve the flat-print counterexample.
* Keep object placement, convexity and local arc detection separate.
  Before promoting either detector, test held-out real images and unrelated
  negative scenes, including line art and printed motifs.
