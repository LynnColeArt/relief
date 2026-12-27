# S2 · What survives without color?

Development runs at 7ea14e0. Every detector sees only an 8-bit grayscale
plane. The 28 scene inputs reuse the RGB bench after Pillow L conversion.
Some views therefore duplicate one another. Compression occurs before
conversion. Photometric tests decode gray values with the inverse sRGB
curve. This approximates radiance for converted color images. The disk
experiment uses scalar sRGB encoding directly. All thresholds were developed
on synthetic fixtures. The models have no training stage.

## A sign ambiguity we can reproduce exactly

Take an orthographic spherical cap in a circular aperture. Write its unit
normal as (s u, s v, w) with s equal to +1 or −1 and w the positive square
root of 1 − u² − v². The diffuse component under light L is

    max(0, s (u Lx + v Ly) + w Lz).

Flipping s and negating Lx and Ly together leaves every intensity unchanged.
The renderer checks byte equality for these twins under each surface finish.
This is an exact symmetry of this model. No optimization or larger search
can remove it. Cast geometry, interreflection and independent information
about the light could supply evidence outside this model.

### Three competitors

The controlled trial supplies the same circular aperture to all fits.
It isolates shading from arc detection. Compare a flat surface allowing an
affine intensity ramp with a dome and a bowl. Fit ambient offset and gain
under nonnegativity constraints for each candidate light. Select lighting
on training pixels and evaluate linear intensity RMSE on alternating
held-out 6 × 6 tiles inside 70% of the radius. Tiles of a single render
are correlated. This is a prediction check, not a held-out scene split.

Blind search covers 24 azimuths at five tilts. The upper-light restriction
uses half the azimuths. The calibrated arm receives the actual vector.
The test uses 12 upper directions and their transverse reversals with
tilts of 23°, 38°, 51° and 64°. Each has one disk of each shape and three
surface finishes, for 216 inputs and 648 fits.

| Clean input | Blind | Assume upper light | Supplied direction |
|---|---|---|---|
| 24 uniform flat disks | 24 flat | 24 flat | 24 flat |
| 24 caps lit from above | 24 unsigned | 24 correct | 24 correct |
| 24 caps lit from below | 24 unsigned | 24 reversed | 24 correct |

Unsigned means that the curved family wins but its signs tie. A flat vote
expresses a preference for the simpler model on low residuals. A flat
photograph of a dome can reproduce arbitrary shading. The plane competitor
does not allow arbitrary paint. A fit does not establish physical curvature.

The threshold for inadequate fit is .022 linear RMSE. A plane below .003
wins when the cap improves it by at most .001. Otherwise a cap needs both
.002 absolute improvement and at least 25% relative improvement over the
plane. Differences under .002 between the two signs count as unsigned.
These are heuristic decisions. See hypotheses.csv for all three errors.

**Stress cases.** A 10% multiplicative brush pattern left no decisive blind
votes in 72 cases. With measured lighting only 12 curved cases were accepted,
all correct. A neutral step shadow reducing one side to 58% intensity caused
all 72 inputs to fail the fit threshold under every policy. Retaining the
rejections matters more than the clean success rate for a mixed scene.

### Can two objects constrain each other?

On a pair of centered disks, compare the direction of the first spatial
moment of opposite-point brightness differences. The radial component
cancels. The remaining direction follows the transverse light up to the
surface sign under rotational symmetry and uniform reflectance. A normalized
dot product above .94 votes same curvature orientation, below −.94 opposite.
Reject weak or inconsistent contrasts. This diagnostic assumes two curved
disks and uses known apertures. It never receives the light vector.

| Lighting on the second disk | Result across 24 pairs |
|---|---|
| Same as first | All 24 relative signs correct |
| Quarter turn | All 24 flagged inconsistent |
| Frontal | All 24 flagged weak |
| Transverse reversal | All 24 relative signs wrong |

The last case is observationally equivalent to changing just the second
surface's sign. A shared light licenses relative constraints only if the
assumption is credible. In a connected group one independently verified
orientation could orient the others. Do not propagate a vote across a
possible lighting change without additional evidence.

## Single-channel scene trials

### Contours and interior support

Gradient Hough proposals pass tests for radial edge alignment, sustained
angular support and a relatively smooth center. Accept a geometric match
within five pixels of both center and radius. Ground truth enters scoring
only. A second test asks whether the interior is consistent with curvature.
Compare the full inner 70% disk with the connected central area after
excluding 3 × 3 neighborhoods spanning more than 22 gray levels. Require
at least 35% retained area. This mask uses image values, including pixels
later used for scoring. Treat its improvement as exploratory.

On the original basket the front two fruit were recovered. The obscured
rear fruit was missed. The rim made both unmasked fits fail. With the
connected interior, the right fruit's held-out RMSE was .01606 for the
plane and .00484 for either sign. On the left the corresponding errors
were .00493 and .00133. Both become convex if upper lighting is assumed.
The identical flat print produces the same two votes. The signed preview
images show only the tested interiors with a neutral exterior. They are
not full object depth maps.

Across the 45 fruit targets the detector matched 22, versus 42 on the
previous color path. Eight additional circles included two on the flat
print. None of the 22 matched circles passed the full-interior curvature
test. With connectivity all 22 passed, as did the two printed circles.
The other six extra proposals did not pass. This filter improves precision
on structural clutter. It cannot repair a missing outline.

### Plane contacts and joint refinement

Use connected components near frequent gray levels to propose a rear
rectangle. For a tall front-facing panel, a 5 × 5 opening first disconnects
thin trim with a similar tone. The rear rectangle gives a first estimate
of the vanishing point and horizontal and vertical spans. Search for
brightness changes near its four diagonal continuations. Exclude the
post and require consistent signed contrast along each seam. This last
check was added after a same-color basket produced an accidental room.

Compare the rectangle alone, four independent robust line fits intersected
by least squares, and one robust fit of y = vy ± m(x − vx). In the joint
fit the unknowns are vy, m and m vx. Project the rectangle half-extents
onto the fitted slope. For each arm use the same inverse-depth plane
intersection and post contact rule as S2. All arms assume an axis-aligned
room with the vanishing point at the rear face center.

| Mean of 12 views | VP error, px | Contact recall | Ratio MAE |
|---|---:|---:|---:|
| Rear rectangle | .150 | 97.61% | .00261 |
| Independent lines | .262 | 98.69% | .00261 |
| Joint lines | .124 | 98.95% | .00277 |

All 12 room views produced estimates. No other view triggered the final
room model. On the bare JPEG 90 image, contact recall rose from 41.6%
on the earlier chromaticity path to 100% with the grayscale rectangle
alone. Both refinements also reached 100%. The improvement arose before
joint fitting. On the textured JPEG 60 image, recall rose from 71.4%
to 84.3% to 87.3%, respectively. Post IoU stayed at .755 on that image.
A better vanishing point did not correct the post. Depth error increased
slightly on average with joint fitting. Retain the rectangle baseline.

The contact metric matches same-orientation label changes within a one-pixel
square, excluding panel edges. Ratio MAE is the mean absolute difference
in axial depth divided by rear depth. The correct rear rectangle center
was exact on 11 views. This suite strongly favors the rectangular model.
No real-image or diffusion performance claim follows from it.

## Replay

Use Python 3.12, OpenCV headless 5.1.0.95, NumPy, Pillow with DejaVu Sans
and the earlier S0 bench dependencies including Torch. No compiled bridge
is called by this run. From the repository root choose a new output path.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/test_mono.py
python3 bench/mono_lab.py zig-out/mono-replay
```

The report uses hypotheses.csv for individual photometric fits and
relative.csv for two-disk comparisons. arcs.csv counts direct detections,
extras and unsigned votes. fits.json stores each circle and its scores
in decision, flat, convex, concave order. A short record indicates missing
support. rooms.csv reports placement and contact accuracy. Each scene
folder includes the exact input and overlays. Cyan circles have evidence
for curvature and amber circles do not. Inward and outward previews are
local alternatives. For rooms, initial, independent and joint PNGs are
white near. NPZ files contain raw distance ratios and surface IDs.

## Decision for S2

Keep color and grayscale proposals as separate sources of evidence.
Preserve both signs while the light is unresolved. Test relative-sign
groups next on partial masks and spatially varying illumination. A useful
artist intervention to evaluate is one sign hint per supported lighting
group. First check how often a wrong shared-light assumption propagates a
wrong sign. Reserve an open lab for recovering missing arcs under occlusion.
