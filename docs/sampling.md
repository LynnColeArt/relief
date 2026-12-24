# Sampling geometry in the transverse regime

**Placement alone.** On the 32 × 32 three-wave G5 fixture, the smallest
tested winding lattice to reach 99% mean height R² used 25 measurements.
The smallest to clear 99% on every one of 200 evaluation phases used
31. It also cleared that threshold on the withheld sites in every trial.
These are empirical thresholds for a family of layouts. Global optimality
over subsets of 1,024 sites has not been established.

![Sampling geometry explorer](sampling.png)

## Geometry-only change to G5

All exposure and depth measurements follow the [G5 model](dense.md).
One noiseless diffuse exposure, 45° light tilt, azimuth 90°, known
albedo 0.6, periodic unit-pitch grid. The height field is a sum of three
sinusoids with amplitudes (0.36, 0.19, 0.11) and frequencies (4,0),
(1,3), (−6,1) cycles per tile. Phases vary independently. The solver
receives no frequency, phase, amplitude or ground-truth normals.
Independent point depths have Gaussian standard deviation 0.005.
The estimator starts from nearest fill and uses the original η = 10,
σ = 0.01, δ = 3, 24 outer and 96 inner steps. The image σ is a fit
parameter. Additive image noise is a separate stress test.

Report R² = 1 − Var(estimate − truth) / Var(truth), with one constant
offset removed. No sign, scale or phase fitting is allowed. A pass means
R² ≥ 0.99 on the entire field. This is stricter than the earlier primary
wave hit rule. The tables include budget-limited runs. Separate columns
give uncentered R², withheld R², absolute withheld RMSE and solver status.

| Design | Depth samples | Coverage | Mean R² | Worst R² | Passes |
|---|---:|---:|---:|---:|---:|
| Original jitter protocol | 64 | 6.250% | 99.528% | 99.263% | 200/200 |
| Winding | 32 | 3.125% | 99.344% | 99.275% | 200/200 |
| Winding | 31 | 3.027% | 99.297% | 99.102% | 200/200 |
| Winding | 30 | 2.930% | 99.255% | 98.953% | 196/200 |
| Winding | 29 | 2.832% | 99.193% | 98.981% | 198/200 |
| Winding | 28 | 2.734% | 99.157% | 98.956% | 197/200 |
| Random without replacement | 28 | 2.734% | 86.187% | 4.276% | 13/200 |
| Winding | 27 | 2.637% | 99.115% | 98.942% | 185/200 |
| Winding | 25 | 2.441% | 99.039% | 98.743% | 145/200 |
| Winding | 24 | 2.344% | 98.993% | 98.734% | 102/200 |
| Winding | 20 | 1.953% | 98.779% | 98.383% | 0/200 |

For N anchors, take i = 0,…,N−1 and place them at

```text
xᵢ = floor(32 i / N)
yᵢ = floor(32 ((s i) mod N) / N).
```

The [search](../bench/results/sampling/sampling-search.csv) evaluates
eight integer steps s from floor(N/2) − 3 through floor(N/2) + 4 for
each N from 16 to 32. Maximize worst R² over 12 development phases, with
mean as a tie breaker. For N = 31 the selected step is 15. Phases come
from the G5 generator with seed 810231 during development and 591736
for the [first 100](../bench/results/sampling/sampling-fixed.csv) and
[second 100](../bench/results/sampling/sampling-repeat.csv) evaluation
trials. Layouts share the depth noise sequence within each trial.
Only selected counts were evaluated outside development. The repeat also
adds exploratory odd-count and jittered controls.

At a flat reference the light measures the y derivative. Offsets constant
along a column are in its null space. Sampling distinct columns constrains
different offsets. Jumping about halfway around the torus between adjacent
samples also varies which phase of the other waves they see. This motivates
the search. More measurements need not improve every trial when the layout
changes. For independent trials, 200 successes in 200 gives a one-sided
95% exact binomial lower bound of about 98.51% on the pass probability
for a prespecified design. Selecting a count after a sweep requires extra
caution. It is not a guarantee on new scenes.

### Changing the slope penalty

With x as above and y alternating between 0 and 16, 12 anchors (1.172%)
at η = 10 passed 6/200. At η = 5 the same locations passed 198/200 with
99.216% mean R². The worst case fell to 84.17%. Only 133/200 cleared
99% when the offset was preserved. Ten samples at η = 5 passed 154/200
and averaged 95.83%. This penalty experiment was motivated by development
results and leaves the G5 defaults unchanged.

## What the image can tell the sampler

A second experiment changes the inference method. It assumes a dominant
transverse sinusoid, diffuse material, a periodic tile and calibrated light.
It infers a frequency from brightness. The fixture's true frequency is
never a solver input.

For a single wave h = A cos(kx + φ) and lateral light along y, let F₀
be the flat direct radiance. To second order in slope,

```text
I = F₀ / sqrt(1 + (Ak sin(kx + φ))²)
  ≈ F₀ [1 − (Ak)²/4 + (Ak)² cos(2kx + 2φ)/4].
```

Average along y. Let C be the largest non-DC Fourier coefficient of that
profile normalized by width. Interpret an even bin as a possible doubled
frequency. Reject negligible, odd and Nyquist peaks. Initialize A with
sqrt(8 |C| / F₀) / k and phase with arg(C)/2. The expansion is a
starting estimate only. Add both signs of this wave to the damped G2
linear solution and fit each with the full G4 nonlinear objective.
The fit uses η = 3, up to 60 outer steps and otherwise the same data
weights. Choose the lower total objective for display. Inspect the
competing-fit flag before using signed relief.

For two candidate depths b ± m plus an unknown constant, subtract the
predicted base b from each measurement. Differencing cancels that
constant. The two hypotheses predict contrasts ±(mᵢ − mⱼ), with noise
variance 2σ². Under equal independent depth noise, choosing opposite
extrema maximizes the squared separation divided by the noise variance.
This is optimal for the **two fixed hypotheses**. It need not be optimal
once the base, frequency or material model is wrong. We separate rows by
half a tile, use the contrast sign to seed one fit and keep both measured
depths as anchors. One sample alone cannot resolve an exact sign twin with
a free additive offset.

| Clean three-wave experiment | Samples | Mean R² | Passes |
|---|---:|---:|---:|
| Linear start, same η and budget | 0 | −66.33% | 0/100 |
| Random pair | 2 | 86.48% | 93/100 |
| Fixed pair at (0,0), (4,16) | 2 | 88.39% | 94/100 |
| Predicted extrema | 2 | 99.45% | 200/200 |
| Opposite starts, image objective | 0 | 99.48% | 200/200 |

[Paired trials](../bench/results/sampling/mode-mixture.csv) include the
alternative fit. The two-anchor run passed at withheld sites in 200/200
and with absolute offsets in 188/200. Image-only depth has no observable
absolute offset. The objective gap between the two fits exceeded 18
on all 200 phases. A second wave with an x slope u changes the squared
slope from (u+p)² to (u−p)² under primary reversal. The difference 4up
can break the symmetry. The experiment demonstrates a useful initialization
for this mixture, without establishing uniqueness.

### Failure controls

- **One transverse wave.** The image is identical under sign reversal.
  The two fitted objective values differ by at most 1.85 × 10⁻¹³.
  The CLI flags ambiguity in 100/100 trials. The numerical preview
  passed 47/100. Two predicted extrema passed 100/100 (99.64% mean).
- **Changing the primary.** With three or five cycles across x instead
  of four, both approaches cleared 99% on 30/30 phases per frequency.
  One image-only three-cycle fit hit its iteration budget.
- **Gaussian image noise.** At standard deviations 0.001, 0.002 and
  0.005, image-only passed 30, 26 and 0 of 30. The adaptive pair passed
  30, 23 and 0. At 0.005 the respective means were 97.69% and 97.76%.
- **Printed stripes.** A reflectance modulation of amplitude 0.04 at
  six cycles redirected the spectral peak. Both methods failed all
  30 trials and exhausted their budgets. A strong peak can belong to paint.

## Reproduction

Zig 0.16 or 0.17 and Python 3 with NumPy suffice. The [Zig API](../src/solver/sampling.zig)
exposes `relief.reconstruction.sampling.latticeInto`, `detect` and
`Mode.orientation`. Packed site indices are zero based. The CLI supports
the y-light case on full periodic grids. The sample request has no supplied
geometry. Its output includes `mode.sites` and both hypotheses. To acquire
the two-point solution, add packed `input.anchors.height` and
`input.anchors.precision` arrays to the same request, with positive
precisions at both requested sites. Keep unmeasured precisions zero.

```sh
zig build dense -Doptimize=ReleaseFast -- examples/transverse.json result.json
python3 bench/reconstruction/sampling_report.py
```

Open `zig-out/sampling.html`. The [saved results](../bench/results/sampling)
support offline regeneration with standard Python alone. Recompute the
individual trials in `zig-out` and verify the published adaptive results
with the following commands.

```sh
zig build install-dense -Doptimize=ReleaseFast
python3 bench/reconstruction/sampling.py --search
python3 bench/reconstruction/sampling.py
python3 bench/reconstruction/sampling.py --repeat
python3 bench/reconstruction/transverse_mode.py
python3 bench/reconstruction/sampling_report.py --refresh
python3 bench/reconstruction/verify_sampling.py
```

The Python driver uses NumPy FFT initialization and invokes the installed
Zig solver. The [replay](../bench/reconstruction/verify_sampling.py)
independently passes the raw image to Zig's direct Fourier estimator for
300 paired trials. It checks sites, frequency, ambiguity, convergence and
threshold decisions. On identifiable estimates, the largest R² difference
was 1.35 × 10⁻⁷. Exact ties have no preferred preview sign.
