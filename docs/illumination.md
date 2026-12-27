# Independent lighting evidence and curvature

Three controlled experiments at bb84cf1. The questions are whether a
directional observation can expose a silently reversed group, where one
additional sign check is most informative, and when curvature can be
transported between surfaces. All inputs are synthetic. The lighting
references are placed and associated by the simulator. Finding suitable
casters, receivers and plane normals in photographs remains open.

## 1 · Directional observations

Each of 24 caps has a local light. The estimator reads a grayscale patch
and, where present, two separate observations generated under that light.

* An orthographic view of a bright, radius-three cylindrical post and
  its shadow on a uniform receiver. Locate the top, estimate background
  brightness by the median and fit the major axis of darkness about the
  post. Choose the direction opposite the shadow. Reject weak, bilateral
  or nonelongated shadows. Intensity noise has standard deviation .018.
  This gives azimuth only. A dark stripe could mimic the same evidence.
* Five brightness readings on equally reflective planar faces of known
  orientation. Fit I = b + n dot g by least squares with unknown ambient
  b and scaled light g. The four side normals have transverse magnitude
  .48 and the fifth faces the camera. Reject rank deficiency, near-frontal
  light or negative forward component. Intensity noise has standard
  deviation .004. One front-facing plane has identical intensity under
  opposite azimuths. Its direction estimate is withheld.

These two observations are independent of the cap intensities, conditional
on illumination. Their association errors can be shared. The graph receives
neither the rendering light nor true sign beyond the first supplied anchor.
The simulator uses the same light parameters to generate all observations.

On a half-scene reversal, mean absolute azimuth errors were .103° for
post shadows, .549° for the five faces and .288° after equal-weight
combination. The post was more accurate in this setup. With per-face
reflectance factors uniform on [.65, 1.35], the face method accepted 15.75
of 24 directions on average. The mean of the per-scene accepted errors was
15.44°. Calibration matters.

### Which graph helps?

Keep one available cue. When both are present require their directed cosine
to reach .94, then normalize their sum. Reject conflicting observations.
The direct estimate compares this direction with the cap brightness vector.
Require absolute cosine at least .94 and brightness vector length at least
three. Its sign is the sign of the dot product. This is already an absolute
orientation under the assumed cap model. The supplied anchor is excluded
from every score.

There are two graph operations. The illumination graph fixes observations
and fills missing vectors by minimizing summed squared differences over
four-neighbor edges. Solve both coordinates with a graph Laplacian. Reject
interpolants shorter than .65 before normalization so opposing neighbors
can cancel. The sign graph multiplies adjacent local signs into relative
constraints and propagates the supplied anchor through connected sites.
Those products are necessarily cycle consistent. An incorrect observation
at the anchor can flip the whole component. The field method therefore
applies the estimated light locally without this second propagation.

| Half-scene reversal, method | Correct | Wrong | Unresolved |
|---|---:|---:|---:|
| Original relative sign graph | 11 | 12 | 0 |
| Clean post alone, sign graph | 23 | 0 | 0 |
| Clean faces alone, sign graph | 23 | 0 | 0 |
| Clean combined cues, direct | 23 | 0 | 0 |
| Half observed, direct | 11.50 | 0 | 11.50 |
| Half observed, nearest cue plus sign graph | 22.04 | .96 | 0 |
| Half observed, illumination field | 19.17 | 0 | 3.83 |
| Incorrect post at some sites, direct | 17.97 | 0 | 5.03 |
| Incorrect post at some sites, illumination field | 21.16 | 0 | 1.84 |
| Both incorrect together, direct or field | 17.97 | 5.03 | 0 |
| Both incorrect together, sign graph | 15.06 | 7.94 | 0 |

Twelve seeds and all 24 anchor locations produce 288 related trials per
row. In the sparse arm a checkerboard alternates phase by seed. Errors
in light association reverse the indicated cue with probability .25 per
site. In the joint failure arm the same sites are wrong for both. A
missing post was also tested. The five faces then carry the full estimate.

The field solved the broad reversal conservatively. With one isolated
reversal it averaged 21.40 correct, .64 wrong and .96 unresolved under
sparse sampling. A change entirely between observations can disappear.
The field is an interpolation prior. Treat it as weaker than a measured
direction. The denser sign graph adds no independent check of an observed
light. Prefer local decisions and preserve missing evidence explicitly.

## 2 · Which orientation should we check next?

Freeze the original sign graph and rank inferred sites by disagreement
between their signed contrast direction and the measured light. Ask for
one exact sign at the strongest challenger. Missing evidence has score
zero, ties use the first index, and trials without any inferred site are
omitted. Ground truth enters only after the site is selected. The metric
is the fraction of choices exposing a wrong sign in the original result.
These are diagnostic hits, not automatic repairs.

| Reversed light region | Uniform random | Farthest from anchor | Clean challenge | Half observed | Both cues can be wrong |
|---|---:|---:|---:|---:|---:|
| One random site | 8.3% | 6.3% | 100% | 36.5% | 12.8% |
| One edge column | 29.0% | 66.7% | 100% | 100% | 44.8% |
| Half the grid | 52.2% | 100% | 100% | 100% | 80.2% |

Random is the exact expected hit rate over eligible non-anchor sites in
these fully connected reversal cases. The isolated reversal moved across
seeds. A good second check can falsify the first orientation assignment.
It does not identify every affected link. Keep the second measurement for
a subsequent lighting-boundary experiment.

## 3 · Continuous curvature

Fit small patches with symmetric 2 × 2 slope matrix H and normals
proportional to (H x, 1). At the horizontal center tangent plane the
eigenvalues of H are signed principal curvatures up to the chosen normal
convention. The known ambient is .09. Samples are fully lit on a 33 × 33
grid over [−1,1]². Let E and O be the even and odd parts of ambient-subtracted
brightness around the center. Then

    O/E = (L_xy dot H x) / L_z
    1/E² = constant × (1 + xᵀ H² x).

In coordinates parallel and perpendicular to the transverse light, write
H = [[a,b],[b,c]]. Regress the first expression for a,b and the second
for H². Its lower diagonal gives the magnitude of c. Its off-diagonal
element b(a+c) tests the signs. If b vanishes, the sign of c is invisible.
The tests verify identical radiance from diag(.53,.27) and diag(.53,−.27)
under the same known light. This is a second ambiguity beyond a reversal
of illumination.

For a sequence of 17 patches choose one of the two transverse candidates
per patch. Dynamic programming minimizes absolute disagreement in b(a+c)
plus .08 times the sum of Frobenius differences between neighbors. A first
sign hint adds a unit penalty for the opposite transverse sign. The first
patch is excluded from scoring. Exact ties favor the first candidate, so
a selected branch alone is not evidence of observability.

| Known light with .002 intensity noise | Local error | Chain | Chain + first sign |
|---|---:|---:|---:|
| Rotating dome | .02662 | .00133 | .00133 |
| Rotating cylinder | .00831 | .00827 | .00827 |
| Rotating saddle | .02378 | .00417 | .00417 |
| Dome to saddle | .02301 | .03706 | .03706 |
| Aligned saddle | .24828 | .18096 | .00143 |
| Hidden transverse reversal | .23154 | .25377 | .30426 |

Entries are mean Frobenius error, 12 seeds × 16 scored patches.
The aligned saddle's height RMSE fell from .05895 to .00034 in normalized
coordinates. With the light instead estimated from the five faces, the
anchored tensor error rose to .03776. For a hidden sign change the same
hint propagates the wrong branch. Smoothness across a surface boundary
can make reconstruction worse. The chain transports one transverse sign
after estimating magnitude locally. No arbitrary-surface recovery follows.

## Replay

Use the previous orientation bench dependencies and a fresh directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/test_light_lab.py
python3 bench/test_orientation.py
python3 bench/light_lab.py zig-out/light-replay
python3 bench/light_gallery.py zig-out/light-replay
```

The archive includes raw trials and grouped summaries. In graph.csv,
base is the original sign graph. Post, faces, fused, harmonic and nearest
use relative sign propagation. Direct uses combined measurements and
field uses their harmonic extension locally. Veto drops all inferred
signs if the anchor disagrees with its own cue. Sensor errors are per-scene
means among accepted readings. See audit.csv for second-check outcomes
and curvature.csv for per-patch tensor and height errors.

Next test automatic caster-to-shadow association and plane reliability on
independent images. Include hard negatives with painted shadows and cast
shadows crossing surfaces. Keep lighting boundaries and physical surface
cuts distinct. Diffusion generation was not evaluated in these labs.
