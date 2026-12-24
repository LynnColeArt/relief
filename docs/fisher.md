# Recoverability atlas IV · Predicting the effect of another wave

Can we tell which additions will improve target recovery before observing
a noisy image? This is a design study on the [complexity grid](complexity.md).
The predictor receives the simulated geometry, lighting and sensor model.
It does not see the trial images, fitted coefficients or measured hit rates.

```sh
zig build complexity -Doptimize=ReleaseFast -- --seed 43
zig build complexity -Doptimize=ReleaseFast -- --seed 44
```

Open the printed report. Switch **Predicted gain** to **Measured gain**,
**Prediction error**, **Full Fisher Δ** or **Target Fisher Δ**. Select
a cell to highlight it on the scatter plot. Rust dots are classification
errors. The two dashed lines mark the decision threshold.

![Forecast and measurement of paired changes in target recovery](fisher.png)

## How accurate is the prediction?

A useful addition increases the target hit rate by **at least 10 percentage
points**. The observed label uses 100 paired trials. It measures effect size
independently of the McNemar significance test. At 90° each evaluation
covers 1,377 distinct comparisons with companion frequencies searched.

| Metric | Seed 43 | Seed 44 |
|---|---:|---:|
| Measured useful additions | 758 | 742 |
| Full minimum eigenvalue, ranking AUC | 0.7984 | 0.8059 |
| Target minimum eigenvalue, ranking AUC | 0.7983 | 0.8058 |
| Sign-aware forecast, ranking AUC | 0.9988 | 0.9984 |
| Correct classifications, sign-aware | 1,354 | 1,358 |
| False alarms / missed gains | 4 / 19 | 10 / 9 |
| Mean absolute error, local proxy (points) | 34.50 | 32.39 |
| Mean absolute error, sign-aware (points) | 3.24 | 2.99 |

AUC is the fraction of useful versus other pairs ordered correctly,
with ties worth half. Eigenvalue rankings use the log ratio of the mean
minimum eigenvalues after and before the addition. A simple rule that
flags any increase in target minimum eigenvalue selected 1,035 cells,
including all useful additions on both seeds. It also flagged 277 and
293 other cells. The sign-aware forecast flagged 743 cells on both seeds.

With supplied companion frequencies the sign-aware mean absolute errors
were 2.80 and 2.45 points. At 85° neither method had any useful additions.
Target recovery was already near saturation. AUC is undefined there.
The HTML table scores the selected panel. The table above pools all 90°
panels for each seed.

**Inspect a large miss.** Set three → four, 90°, B = (0, 3), fixed RMS slope,
and add (6, 1) on seed 43. The forecast was +84.3 points. Recovery gained
82 points with supplied frequencies but only 29 with search. Both views
use the same prediction. It assumes correct frequency support.

## Local information

For noiseless calibrated intensity $f(\theta)$, the parameters are real
and imaginary Fourier height coefficients in pixel pitches. The Jacobian
includes the full normalized shading law and the camera blur. With independent
Gaussian read noise of variance $\sigma^2$, the Fisher matrix is

$$
F=J^T J/\sigma^2,\qquad
F_A=F_{AA}-F_{AB} F_{BB}^{-1} F_{BA}.
$$

Here A indexes the two target coefficients and B all companion coefficients.
The Schur complement permits companions to adjust. The smallest eigenvalue
of $F_A$ describes the least constrained local target direction. The full
minimum eigenvalue may instead belong to a companion. The implementation
uses cyclic Jacobi rotations and undamped elimination. Rank-deficient
blocks fail explicitly on this fixed grid.

For target amplitude a, a coefficient error of norm at most $0.2a$ guarantees
the amplitude tolerance and limits phase error to arcsin(0.2), below 15°.
Under the local Gaussian approximation with covariance $F_A^{-1}$, a
conservative proxy for the hit probability is

$$
p_{local}=1-\exp[-(0.2a)^2\lambda_{min}(F_A)/2].
$$

This is the probability of an inscribed disk in whitened two-dimensional
coordinates. It is conditional on the correct solution branch and efficient
local estimation. It is not a guarantee for the actual estimator. Even when
the target and its negative are observationally identical, the local proxy
can exceed 99.99%.

## Accounting for sign

At 90° the solver compares opposite signs. Let $\theta_-$ negate the target
and retain all companion coefficients. Define $r=f(\theta)-f(\theta_-)$
and evaluate the Jacobian $J_-$ at the alternative. The approximate distance
to the competing branch in noise units is

$$
d^2=\min_u\|r-J_-u\|^2/\sigma^2.
$$

The code eliminates all coefficients from the normal equations at the
alternative. This linear projection lets the competing solution adjust.
The finite image difference supplies information absent from a local
Fisher matrix alone.

For two fixed Gaussian means at distance d, the difference in squared
residuals in noise units has mean $d^2$ and standard deviation $2d$ under
the true mean. The solver requires a gap of $2\log 9$. This motivates

$$
p_{forecast}=p_{local}\,\Phi(d/2-\log(9)/d).
$$

Set the sign factor to zero at zero distance. At 85° the estimator uses
a direct signed initialization, so the forecast uses the local proxy alone
and the distance column is an unused zero. The Gaussian comparison and
product are approximations because both fits use the same noisy observations.
The forecast does not model frequency selection or optimizer failures.

## Reproducibility and scope

The [implementation](../bench/reconstruction/fisher.zig) averages each
quantity over 32 noiseless phase configurations from design seed 1729 in
a separate stream. It averages the per-phase forecasts before differencing.
The CSV reports mean eigenvalues, probabilities and distances before and
after each addition. Probabilities range from zero to one. Multiply their
difference by 100 for percentage points. The [runner](../bench/reconstruction/complexity.zig)
uses the same predictions for supplied and searched frequencies.

The threshold was chosen before scoring. Seed 41 was used for development.
The predictions are identical across evaluation seeds 41, 43 and 44.
Seeds 43 and 44 change the trial phases and noise on the same geometry
grid. Cells share baselines and draws. These scores describe the grid
and do not establish independent-sample confidence or transfer to new
surface families, unknown lighting or photographs.
