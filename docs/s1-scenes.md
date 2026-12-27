# S1 · What known surfaces buy us

Measured at 8cbb435. Four basket appearances and three corridor variants
reuse two synthetic geometries from S0. These are controlled development
experiments. No diffusion model was run. The strongest results use
information unavailable to an automatic RGB solver.

## Basket · separate placement from curvature

The S0 silhouette result needs qualification. On the patterned basket,
substituting the true foreground union in Portrait reduced whole-frame
mean absolute error from .492 to .062. **On foreground pixels alone it
increased from .177 to .209.** The background became correct while the
object was still misplaced. Relative fruit shape improved slightly.

| Patterned basket | Correct / reversed / tied | Foreground MAE | Fruit shape error |
|---|---:|---:|---:|
| Scene | 6 / 0 / 2 | .2120 | .04576 |
| Scene given seven true owners | 4 / 2 / 2 | .2799 | .04427 |
| Automatic Portrait | 3 / 0 / 5 | .1766 | .04159 |
| True silhouette | 7 / 1 / 0 | .2087 | .03296 |
| Separate Portrait pass per owner | 6 / 1 / 1 | .2477 | .04038 |
| Silhouette plus two rim relations | 7 / 0 / 1 | .2134 | .03296 |
| One measured constant per owner | 7 / 0 / 1 | .02287 | .04427 |
| Silhouette plus one offset per owner | 8 / 0 / 0 | .04900 | .03296 |
| Separate passes plus offsets | 8 / 0 / 0 | .05263 | .04038 |
| Convex arc fits plus offsets | 8 / 0 / 0 | .00388 | .00052 |
| Concave arc fits plus offsets | 7 / 1 / 0 | .04182 | .08791 |

**Owner substitution.** The same native Scene junction solver accepts
dense IDs directly through scene.order. Each visible patch of one ID shares
one distance, even across disconnected pieces. The true owners remove
background texture from the depth map and increase cut precision from
24.5% to 80.6%. They also produce two conflicts in ten junctions and put
the handle behind the background. This result repeats across all four
appearances by construction. Correct boundaries do not tell us which
side owns an occlusion or how a surface bends.

**Relative placement.** The native guidance solver received two owner
relations, rim before red and rim before green. The withheld rim versus
rear fruit margin moved from −.0635 to +.0032, still inside the ±.02 tie
band. The separate placement experiment chooses one visible pixel nearest
each eligible region's centroid, excluding a six-pixel square radius around
all probe centers. It reads seven exact distances including the background.
Each surface gets one additive offset to match its reading, followed by
clipping. Samples avoid the 7 × 7 scoring patches but do constrain those
same objects. The seven readings fix placement for these comparisons.
They provide no direct estimate of within-fruit shape.

**Shape lab.** Supply the three fruit IDs, orthographic scale and the
hypothesis that each visible cap is spherical. Fit circles by least squares
to half-pixel edge midpoints where each fruit touches background. Omit
contacts with the rim and other fruits. Estimated radii were 51.91, 54.87
and 62.92 px against 52, 55 and 63. The fit never reads the generator's
centers or radii. Use ±sqrt(r² − radial distance²) inside the fitted arc,
clamped at the silhouette, and hold other owners flat. Match the same
seven readings in both signs. The green crown margin changes from +.0968
to −.0968. The concave control still passes seven probes. **Keep the signed
shape check even when every object seems properly placed.** The experiment
supplies the shape family and explores both signs. It cannot select the
right hypothesis from an outline alone.

## Corridor · put the planes in one coordinate system

| Textured corridor | Correct / reversed / tied | Fixed-scale MAE |
|---|---:|---:|
| Automatic Scene | 5 / 1 / 2 | .31954 |
| Scene given six true owners | 4 / 0 / 4 | .33216 |
| Native facade fit per plane | 7 / 1 / 0 | .28962 |
| Contact geometry with Scene scale | 8 / 0 / 0 | .22501 |
| Contact geometry with one rear depth | 8 / 0 / 0 | .00240 |
| Same with exact vanishing point | 8 / 0 / 0 | .00240 |
| Estimated vanishing point shifted +8 px on both axes | 8 / 0 / 0 | .03883 |
| Rear depth underestimated by 10% | 8 / 0 / 0 | .05102 |

**Existing estimator.** Give the facade solver each plane mask in turn,
rotating the floor and ceiling by 90° into its local frame. Preserve Scene
outside the selected plane or on refusal. Both walls and floor succeeded.
The ceiling lacked evidence and retained its reversed slope. All four fits
declined on the bare corridor. Per-plane depth means still inherit Scene's
placement. Four of the eight probes target the same post.

**New bench model.** Assume a level, axis-aligned rectangular tunnel,
a perpendicular rear wall and a front-facing panel resting on the floor.
Supply the labeled surfaces and their roles. Fit four lines to wall/slab
contacts by orthogonal regression. Intersect them by least squares. The
estimated vanishing point was (255.972, 192.000), within .03 px of truth
on the original view. No camera focal length or physical room dimensions
enter this fit.

For a side wall let b be the x coordinate of its rear contact and v the
horizontal vanishing coordinate. Pinhole projection gives

    Z(x) / Z_back = (b − v) / (x − v).

Use y for ceiling and floor. Read the rear contacts at the rear mask's
half-pixel bounds. Evaluate the floor ratio at the panel's bottom edge to
place the entire post. This leaves one overall scale free. Without any
depth readings the mean absolute error in Z/Z_back was .00200. The ratio
map has a different zero from S0 distance, so its fixed-scale fields are
blank. Setting Z_back from Scene gives 6.066 instead of 12, clipping near
surfaces after conversion. One reference reading at (230,175) fixes the
scale under the known S0 distance convention. The calibrated MAE was
.00240 on both the moved-post and bare variants as well.

The rear wall is at the far normalization bound in this fixture. The
very low errors reflect the matched box model, exact masks and calibration.
An eight-pixel vanishing-point error lowers cut precision from 100% to 57%
while leaving every ordering check correct. Inspect continuity and scale
before accepting a map for conditioning.

## Replay

Run from the Relief root with Zig 0.16, NumPy, Pillow, PyTorch and DejaVu
Sans regular and bold. Use a fresh output directory. The test bridge trusts
buffer sizes supplied by the Python harness.

```sh
zig build test
zig build comfy -Doptimize=ReleaseFast
zig build-lib -dynamic -OReleaseFast --dep relief -Mroot=bench/s1.zig -Mrelief=src/root.zig -femit-bin=zig-out/s1.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/test_s1.py
python3 bench/s1.py zig-out/s1-replay
```

Read comparison.png with white near in grayscale. Spectral exports use
the same distance plane. Each case includes source RGB, raw planes and
IDs. Manifest entries record junction counts and conflicts, sample sites,
circle fits or facade statuses and calibration. Pairs use S0 median
differences, far minus near. Fruit shape error averages the three standard
deviations of signed depth error, removing one offset per fruit. Foreground
MAE excludes ID zero. Room ratio error divides each camera depth field by
its own rear median. Flat-print ambiguity stays in S0 because the print
has none of the assumed surfaces.

## Next discriminating tests

1. Vary fruit eccentricity and visible arc length. Add painted discs and
   concave bowls. Compare convex, concave and flat hypotheses with independent
   interior evidence. Perturb masks before trusting an arc fit.
2. Recover room contacts from RGB line segments. Withhold one junction,
   vary camera pitch and move the post off the floor. Measure where the
   shared model should decline. Keep known masks as the reference arm.
3. Reserve an open lab for unexpected errors. For diffusion trials include
   the inverted fruit and shifted vanishing point as negative controls.
   Both would look successful under a coarse ordering score.
