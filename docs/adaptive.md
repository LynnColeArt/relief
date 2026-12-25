# Adaptive depth acquisition at 90°

[Sampling geometry](sampling.md) showed how two signed starts can settle
the orientation of a transverse wave. Here a depth sensor can ask for
one more point after seeing every previous answer.

**Four adaptive depths at image σ = 0.03, ten at σ = 0.075.** The latter
requires reopening the frequency search. A fixed winding sequence with
the same search did even better at high noise.

| Image σ | Image only / 100 | Adaptive | Winding | Random |
|---|---:|---:|---:|---:|
| 0 to 0.01 | 100 | 0 | 0 | 0 |
| 0.02 | 97 | 2 | 2 | 3 |
| 0.03 | 67 | 4 | 5 | 6 |
| 0.04 | 40 | 9 | 7 | 10 |
| 0.05 | 21 | 8 | 7 | 10 |
| 0.075 | 1 | 10 | 8 | 10 |

The last three columns give the first tested budget with 100/100
passes. Rows from 0.04 onward use the expanded decoder. Earlier
rows use the initial bank. An image-only pass means height R² ≥ 0.99.
These are empirical crossings, not global minima or monotone guarantees.

**Fresh draws.** At σ = 0.01, 0.02 and 0.03 the adaptive budgets above
also passed 50/50. At higher noise, the table below shows both sets at
the first budget passing each set simultaneously. This combines evidence
after inspection. It does not give an independent reliability guarantee.

| σ | Adaptive depths | Winding depths | Adaptive at one fewer / 150 | Winding at one fewer / 150 |
|---|---:|---:|---:|---:|
| 0.04 | 9 | 7 | 149 | untested with expanded decoder |
| 0.05 | 9 | 8 | 149 | 149 |
| 0.075 | 10 | 9 | 149 | 149 |

At σ = 0.03, two adaptive readings gave 94/100 passes versus 80/100 for
both controls. At 0.04, 0.05 and 0.075 the initial adaptive bank reached
only 98, 79 and 26 passes respectively after 16 readings. In all 400
main trials at σ ≥ 0.03, a post hoc projection check found that success
at 16 coincided exactly with the bank containing the true frequency
triple. The fixed design's high-noise advantage is specific to these
frequencies and this decoder. The acquisition score considers only
hypotheses still in the bank.

![Adaptive depth atlas](adaptive.png)

## What changed

The library exposes an allocation-free [Zig selector](../src/solver/design.zig)
through `relief.reconstruction.design.next(weights, means, variances, taken)`.
Pass K nonnegative weights, two K × N hypothesis-major arrays of marginal
depth predictions and a byte mask of N unavailable sites. The result is
an optional raster index with the two contributions to its score. Null
means all sites are masked. A zero score can still win if every available
site is uninformative. Refresh the predictions after reading the depth.
The first call uses separately centered surfaces when the datum is unknown.

The experiment drives this function through a [C ABI](../bench/reconstruction/design.zig).
The [inference code](../bench/reconstruction/adaptive.py) is a NumPy
research model for periodic three-wave surfaces. It changes the prior
substantially relative to G5. The gains at zero readings come from that
model. The dense solver and its noise results are unchanged.

For normalized weights w and predicted means m and variances v, choose
the largest available predictive variance

    M(x) = Σ wₕ mₕ(x)
    V(x) = Σ wₕ (mₕ(x) − M(x))² + Σ wₕ vₕ(x).

This rewards both disagreement across surfaces and uncertainty within
each surface. The cost is O(KN) time and O(1) extra storage per decision.
All points have the same depth noise variance. For a single Gaussian
posterior and a known datum this ranks points by information gain
½ log(1 + V/σ²). For a mixture it is a heuristic. It does not optimize
global height error directly. When a single branch dominates, its
covariance update depends only on locations, so the remaining sequence
can be nearly independent of the measured values.

## How the predictions evolve

1. Use the G5 32 × 32 tile, calibrated 45° tilt, 90° azimuth, albedo
   0.6 and independent additive Gaussian image noise of known σ. The
   estimator knows that there is one transverse and two oblique integer
   Fourier modes. It receives no frequencies, phases or amplitudes.
2. Take two candidate fundamental frequencies from the strongest even
   non-Nyquist peaks of column-mean brightness. Try both signs. Retain
   the strongest oblique image peak and one of the next four. This gives
   16 starts with six real coefficients each. Fit the analytic diffuse
   model with 12 damped Gauss–Newton steps. Use relative likelihood
   exp(−SSE/(2σ²)) and local covariance σ²(JᵀJ + 10⁻⁷I)⁻¹, flooring
   σ at 0.0001. These approximate weights ignore model volumes and
   repeated minima. The image fit assumes illuminated slopes.
3. Depth noise has standard deviation 0.005. The first reading d at row
   b introduces an unknown offset with mean d − bμ, variance
   σ²_depth + bCbᵀ and coefficient cross covariance −Cbᵀ. Marginalizing
   a flat datum gives no first-reading shape or model evidence.
4. For each subsequent measurement augment the basis row with a constant.
   With innovation e = d − bμ, u = Cbᵀ and S = σ²_depth + bu, update
   log weight by −½(log S + e²/S), mean by ue/S and covariance by
   −uuᵀ/S. Use the mixture mean as the reconstructed field.
5. Compare against a random permutation and the first sites of the
   previous 31-point winding lattice in index order. The winding prefix
   covers only part of the tile. It is a fixed sequence control, not a
   separately optimized design at each budget.

### Reopening the search

Depth values cannot give positive mass to a missing frequency. In a
second decoding pass, [expand.py](../bench/reconstruction/expand.py)
holds the strongest oblique peak fixed and tests 7 transverse frequencies
against 449 possible remaining oblique frequencies. For each of the
3,143 combinations, subtract the sample mean and solve a ridge regression
with penalty 10⁻⁵ for six coefficients. Rank by noise-weighted squared
depth error plus image error on 64 fixed pixels. Render the best 24 on
the full tile and minimize the combined score. The same measurement
prefix goes to both decoders. The expanded fit uses the image to rank
depth fits, which can hurt at small budgets. Seven is the first budget
tested here because the depth fit has six coefficients and a free datum.
It is not a lower bound for a joint image and depth estimator.

## Scoring and failure controls

Score R² = 1 − Var(estimate − truth) / Var(truth) across the entire
tile. Only a constant offset is removed. Score every budget independently,
including failures. No ground truth enters the point selector or model
ranking. For each trial, all methods see the same image noise realization
scaled by σ and the same depth noise at each site. The 100 phase seeds
are reused across noise levels. Holdout trials 1000–1049 change phases
and sensor draws while keeping the surface family fixed.

The simulated stopping policy accepts the first relative predicted
variance at or below 0.0025, with a cap of 16 readings. Its numerator
is the weighted sum of half the six-coefficient covariance trace and
the spatial variance of each branch's deviation from the mixture mean.
The denominator adds the spatial variance of the mixture mean. This
ratio uses orthogonality on the full periodic tile. The policy is
evaluated separately from fixed budgets. At σ = 0.03 it used 3.19
readings on average and passed 99/100. At σ = 0.05 it stopped after
5.03 on average and passed only 79/100.

Adding a fourth wave of amplitude 0.06 and frequency (3, −2) puts
about 2% of height variance outside the model. All 60 controls at
σ = 0.005 and 0.03 stopped incorrectly. A small predicted variance
is unsafe when the model class misses real geometry.

## Reproduction

From the repository root on Linux with Zig 0.16 and NumPy, generate
the offline explorer from the [checked-in rows](../bench/results/adaptive)
with `python3 -s bench/reconstruction/adaptive_report.py`. To rerun the
simulation, use the following commands. The expansion reads the freshly
generated paths in zig-out. The report reads the archived CSV files.

```sh
zig build test
zig build install-design -Doptimize=ReleaseFast
export OPENBLAS_NUM_THREADS=1
python3 -s bench/reconstruction/adaptive.py
python3 -s bench/reconstruction/check_design.py
python3 -s bench/reconstruction/expand.py
python3 -s bench/reconstruction/design_holdout.py
```

The checks include a batch least-squares comparison at every budget,
an exact sign pair with a large unknown offset, and a fourth-wave control.
Near-tied sites and rankings can vary across numerical libraries.
