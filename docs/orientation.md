# One known curvature orientation

At 3354572 the graph experiment asks which way a visible cap bends. Its
inputs are single-channel patches of already identified surfaces and one
true dome/bowl label. On a 4 × 6 array of equal spherical caps, one sign
oriented the other 23 under a common light. A 180° lighting change at the
anchor alone inverted all 23 without a single contradictory cycle.

**Try it.** Open explorer.html locally. Choose the isolated reversal and
click the upper-left disk, then any other disk. The selected sign is
correct in both trials. The anchor changes which lighting group inherits
the wrong interpretation. In the ring trial, switch between neighbors
and first-path propagation to see what the cycle check prevents.

## What the graph knows

Each node carries an unknown sign s in {−1,+1}. Estimate an image-plane
vector from opposite brightness samples in the inner 64% of the aperture.
Fit the half-difference to normalized image coordinates by least squares.
This corrects for asymmetric coverage where enough opposite pairs remain.
Reject under 25% area, poorly conditioned fits and vectors shorter than
three gray levels per normalized radius. Positive reflectance and a
common transverse light direction make two vectors parallel or antiparallel
depending on whether the signs agree.

For each candidate pair, keep an edge if the absolute cosine is at least
.94. Its sign e is the sign of the dot product. A breadth-first traversal
enforces s_i s_j = e_ij. Each connected component has a free overall sign.
A negative product around any cycle makes the constraints contradictory.
Withhold all inferred signs in that component. Preserve the supplied
anchor, and leave unanchored components unresolved. Traversal takes linear
work in vertices and accepted edges. Trying every pair costs quadratic work.

**Why a consistent graph can fail.** Let b_i be −1 where the transverse
light has been reversed and +1 elsewhere. The measured edge then satisfies

    e_ij = (s_i b_i) (s_j b_j).

Every cycle product is positive because each factor occurs twice. Given
the true sign at a, the graph returns s_i b_i b_a. A surface is wrong
exactly when its reversal state differs from the anchor's. More edges
cannot fix this symmetry. If m of N lights reverse, uniformly selecting
one anchor gives 2m(N−m)/N wrong signs on average under full connectivity.
The one-reversal mean of 1.92 hides two outcomes, one wrong sign for 23
anchor choices and 23 wrong signs for the exceptional choice.

## Measurements

Each case uses 12 seeded arrangements of 12 domes and 12 bowls with random
base azimuth and tilt of 27–62 degrees. Reuse each rendering for every
anchor position. The 288 choices in a row are dependent trials, not 288
independent scenes. Counts exclude the anchor. Local links are horizontal
and vertical neighbors, except for the deliberately contradictory ring.

| Local propagation | Correct of 23 | Wrong | Unresolved | Relative RMSE |
|---|---:|---:|---:|---:|
| Common light | 23 | 0 | 0 | 0 |
| 15° change per grid step | 23 | 0 | 0 | 0 |
| 90° change across half | 11 | 0 | 12 | .722 |
| 180° change across half | 11 | 12 | 0 | 1.445 |
| One column reversed | 16.33 | 6.67 | 0 | 1.077 |
| Frontal lighting in one column | 7.83 | 0 | 15.17 | .812 |
| Random azimuth offsets ±35° | 9.24 | 0 | 13.76 | .773 |
| Partial visibility | 14.28 | 0 | 8.72 | .616 |
| Brush texture | 23 | 0 | 0 | 0 |
| Step shadow | 6.60 | 1.00 | 15.40 | .918 |
| Contradictory ring | 0 | 0 | 23 | 1 |

Relative RMSE assumes equal, known unsigned shapes with zero relief as
the fallback. Pool squared errors before taking the square root. With
W wrong and U unresolved signs the ratio against always predicting flat
is sqrt((4W+U)/23). A wrong sign costs four times the squared error of
withholding it. A value above one means flattening would be more accurate.
This metric isolates orientation. It does not measure automatic detection,
surface offsets or recovered metric depth.

**Angle sweep.** Rotate the light over half the grid in 5° increments.
All 23 signs were correct at 0–15°. The other half disconnected at 20–160°.
At 165–180° all 12 signs on the opposite side were wrong without warning.
These bands follow the cosine gate (acos(.94) ≈ 19.95°). They are not
universal illumination limits.

**Connectivity.** Gradual 15° steps accumulate to 120° corner to corner.
A direct comparison with the anchor oriented only 8.17 other caps on
average. Local propagation reached all 23. With scattered lighting, all
pairs reached 23 against 9.24 locally. Dense linking also crossed a frontal
band, increasing correct signs from 7.83 to 15.83. It did nothing for
coherent reversal. On the ring the light azimuth advances 7.5° per
surface, leaving a final 172.5° jump back to the first. The closing edge
forces a negative product. Following the first traversal path through the
contradiction instead of withholding produced 11.92 errors on average.

**Stress controls.** Partial masks remove one side with a randomly oriented
cut 2–32 pixels from center. The brush and shadow fields reproduce the
previous monochrome lab. Brush success is conditional on already knowing
the patches are curved. The earlier shape classifier rejected the brush
renders, so combining these stages would not automatically yield 23 signs.

## Transfer to the basket

Re-run the monochrome circle detector and interior tests. Supply only the
left supported fruit's convex sign. The two observed directions have
cosine .99943. The resulting convex interpretation of the right fruit
has centered shape RMSE .608 px, compared with 5.102 px flat and 10.098 px
inverted. This uses the automatically fitted spherical radius. Score the
common supported area, 55.1% of the right fruit's visible pixels, after
removing one mean offset. The rear fruit still lacks a usable arc. This
is a two-node demonstration on a synthetic basket and says nothing about
absolute placement. Real image and diffusion behavior remain untested.

## Replay

Use the monochrome bench environment, including NumPy, Pillow, PyTorch,
OpenCV headless 5.1.0.95 and DejaVu Sans. Choose a fresh directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/test_orientation.py
python3 bench/orientation_lab.py zig-out/orientation-replay
```

trials.csv holds per-anchor outcomes. In summary.csv each row averages
one method and condition. The tree control keeps the first path even when
contradictions exist. The star compares each surface directly to the
anchor. The explorer replays seed zero for all four methods. Only its
evaluation colors and reference view use ground truth beyond the anchor.

The next test should use independent light evidence or a second sign in
a different suspected lighting zone, then measure how many silent errors
become detectable. One anchor per connected component solves the algebraic
freedom of sign. It cannot validate a shared-light assumption.
