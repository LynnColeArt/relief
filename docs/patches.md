# G3 · Local quadratic alternatives

A local shape prior helped with the false (−2, 1) wave in the
[G2 experiment](recovery.md). Stronger gradient regularization produced
most of the improvement. We keep both controls so the incremental effect
of the prior is measurable.

![Five estimates and signed profiles for the three-wave mixture](patches.png)

## What changed at 60°?

These are paired means over the original 12 phase draws of the noiseless
three-wave tile. All estimators see the same linear exposure, pixel pitch,
light direction and constant albedo. Only scoring uses the true heights,
slopes or wave vectors. R² removes a single constant offset. Gain is
the primary amplitude divided by 0.36. The true (−2, 1) amplitude is zero.

| Estimate | Height R² | (−2, 1) amplitude | Primary gain | Primary hits |
|---|---:|---:|---:|---:|
| G2, original | −65.33% | 0.53958 | 0.964 | 12/12 |
| 9 × 9 | 38.51% | 0.00246 | 0.151 | 0/12 |
| 17 × 17 | 11.36% | 0.00268 | 0.028 | 0/12 |
| 33 × 33 | −0.33% | 0.00006 | 0.001 | 0/12 |
| Selected scale | 30.57% | 0.00362 | 0.108 | 0/12 |
| Sign consensus | 35.76% | 0.00374 | 0.143 | 0/12 |
| G2, stronger damping | 94.78% | 0.04189 | 0.809 | 12/12 |
| Hybrid | 95.72% | 0.03869 | 0.833 | 12/12 |

The hybrid reduces false amplitude by 92.83% relative to G2. At the
same damping, adding consensus cuts remaining squared height error by
about 18%. The gain of 0.833 is close to the 0.8 hit threshold. Original
G2 recovered the primary amplitude more faithfully even as its false
wave dominated the total error. A low false amplitude by itself can also
be achieved by returning a flat field.

We first tested unpenalized patches. At 60°, consensus alone scored
−546.96%, the hybrid −34.10%, and 78.18% of selected fits reached the
16-step budget. We then introduced a quadratic slope penalty. This is
an exploratory change informed by the first run. Both runs are in the
explorer. We froze the settings before drawing phases 12–23.

The hybrid beat the damped control on all 12 original and all 12 fresh
60° phases. On the fresh phases it reached 95.71% against 94.78%.
Increasing the fitting budget from 16 to 48 steps on the original draws
reduced cap incidence from 51.47% to 13.41% and moved the hybrid score
from 95.72% to 95.74%. These are phase repeats of one frequency mixture.
They do not establish generalization to new surfaces or real images.

## Controls and limitations

| Three-wave condition | G2 | Damped G2 | Hybrid |
|---|---:|---:|---:|
| 0° | 98.35% | 95.43% | 95.96% |
| 60° | −65.33% | 94.78% | 95.72% |
| 90° | 19.53% | 21.51% | 21.42% |
| Shallow mixture, 60° | 95.75% | 97.52% | 98.14% |

At 90° the primary is in the directional null. The hybrid's primary
gain is about 0.0002. At 0° the original inverse wins. There is no
automatic switch between solvers. The flat painted twin at 0° has the
same brightness as a geometric eight-pixel wave. All methods that
recover this wave also mistake the paint for geometry.

**Sampling bandwidth.** Mean height R² at 0° on single waves shows how
quickly local fits lose detail. These are regularized fits.

| Period | 9 × 9 | 17 × 17 | 33 × 33 | Hybrid |
|---|---:|---:|---:|---:|
| 16 px | 97.18% | 78.07% | 13.14% | 99.98% |
| 8 px | 80.58% | 19.02% | 0.40% | 99.86% |
| 4 px | 25.33% | −0.15% | −0.61% | 92.60% |
| 2⅔ px | 7.52% | 1.13% | 0.71% | 4.00% |

## Local model

Use physical offsets d from the center and R equal to the pixel radius
times the larger pitch. Write u = d/R. Estimate five parameters
(gₓ, gᵧ, Bₓₓ, Bₓᵧ, Bᵧᵧ) where B = R H is a scaled symmetric Hessian.
The predicted slope is s = g + B u. Additive height is unobservable.
For unit light ℓ, unit power, albedo ρ and zero ambient, predict

```text
f = ρ max(0, ℓₓ sₓ + ℓᵧ sᵧ − ℓᶻ) / sqrt(1 + s·s)
∂f/∂s = ρ ℓₓᵧ / sqrt(1 + s·s) − f s / (1 + s·s)    when lit
J = (a, b, a uₓ, a uᵧ + b uₓ, b uᵧ)                for (a,b) = ∂f/∂s
```

Use the inactive derivative at the clamp. Multiply each data row and
residual by the square root of a Gaussian weight w with standard
deviation one third of the window radius in pixels. The objective is

```text
Σ w (y − f)² / Σ w + τ (‖g‖² + ‖B‖²_F / 9).
```

The penalty is the expected squared slope under an isotropic Gaussian
in u with standard deviation 1/3. Set τ to zero for the independent
unpenalized baseline or 0.009 for the regularized experiment. Both
starts have zero center slope and B = ±0.35 I. Each damped Gauss–Newton
step solves the augmented system with column-pivoted Householder QR.
Accepted steps decrease the objective. Rejections consume budget.
Report training RMSE, effective support (Σ w)² / Σ w², rank and singular
ratio from the weighted data Jacobian alone. A one-sided Jacobi SVD on
its triangular factor ignores singular values ≤ 10⁻⁹ times the largest
for rank counting. Tests use independently rotated matrices with known
singular spectra and a noiseless quadratic on anisotropic pixels.

### Selection and integration

- Hold out pixels with (dx + 2 dy) mod 5 = 1 in the central 9 × 9.
  This gives 16 common validation sites on full patches. Rank candidate
  fits by validation RMSE times (1 + 0.001 / max(σmin/σmax, 10⁻⁹)).
  Both starts remain accessible. This heuristic ranks image prediction.
  The fixed small window wins on geometry at 60°.
- Reject footprints crossing missing support or a cut. Clip at open
  boundaries. Periodic windows use distinct samples only, so 33 × 33
  on the 32 × 32 tile uses offsets −16 through 15 along each axis.
  The experiment assumes identity optics and independent samples.
  Correlated blur requires a validation buffer and remains outside G3.
- Mark a pair ambiguous if the chosen fit loses rank or the alternate
  has comparable validation error (within 5% plus 10⁻¹⁰) and conflicts
  in slope sign or curvature. A full-rank fit can still be ambiguous.
- Evaluate the four adjacent selected fits at the center. Average with
  the center only when no slope component takes both signs beyond ±0.01.
  Otherwise flag conflict and retain the center. These diagnostics do
  not veto estimates in the experiment. At 60°, 42.59% conflict, 12.31%
  are ambiguous and 51.47% reach the cap. Consensus slope vector RMSE
  changes from 0.20133 to 0.19690 after G2 cubic integration.
- Let h be this integrated field. The hybrid uses the G2 flat-plane
  response F₀ and derivative L. Solve for correction u, then return h + u.

```text
minimize ‖Lu − (y − F₀ − Lh)‖² + η ‖G u‖² + λ ‖K u‖²
```

Keep λ = 10⁻⁵ throughout. The original η is 10⁻⁴. The damped control and
hybrid use η = 0.009, five percent of the squared flat-plane response
norm for this calibration. The control sets h = 0. The patch prior and
exposure come from the same observations. Their errors are correlated.

## Reproduction and API

```sh
zig build test
zig build test -Doptimize=ReleaseSafe
zig build patches -Doptimize=ReleaseFast
```

Open `zig-out/patches.html` offline. The [benchmark](../bench/reconstruction/patches.zig)
also writes `zig-out/patches.json` with the first phase fields and all
per-trial scores. Six workers process independent phase draws. The
[patch API](../src/solver/patches.zig) lives at
`relief.reconstruction.patches`. Allocate one reusable `Workspace` per worker.
Call `fitAt` for one window or `selectAt` for all three with a packed
raster center index. Null means no supported fit. Inspect `chosen()`,
`ambiguous()` and both fits before using `best()`. The returned Hessian
is in physical units. `Fit.at` takes physical offsets. `Consensus` combines
predictions at one location. Supply the slopes as unnormalized normals
(p, q, −1) to `integrateInto`, then pass the packed result as `Image.prior`
to `linearInto`. Keep prior, output and scratch storage disjoint.
