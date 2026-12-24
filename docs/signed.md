# Atlas VII · Ridge or valley?

[Atlas VI](competing.md) left 4,366 accepted errors at the 90% cutoff.
All had the right dominant frequency. Of those, 4,365 coefficients lay
in the opposite complex half-plane from the truth. A half-plane error
means a wrapped phase difference greater than 90°. Reversing the sign
alone need not bring the coefficient inside both geometric tolerances.

## What changed?

**484 of the 4,366 accepted misses became geometrically correct.**
Of those, 483 remained above the acceptance threshold. Across all
1,652,400 added-wave tiles, including low-confidence estimates,
the solver reversed 6,219 signs. It turned 6,163 misses into hits and
56 hits into misses. The predicted dominant frequency never changed.

![True wave, incorrect Atlas VI sign and corrected Atlas VII sign](signed.png)

In seed 46, choose four cycles, three waves, 90°, B = (0,3), fixed
height and added (−6,1). Trial 16 went from a 97.2% confident miss to
a 99.9% confident hit. The viewer selects the first accepted correction
in each cell when available, otherwise trial one. These examples are
selected after scoring.

### At the original 90% cutoff

| Method | Accepted tiles | Coverage | Accepted errors | Accuracy among accepted |
|---|---:|---:|---:|---:|
| Atlas VI | 1,441,971 | 87.27% | 4,366 | 99.697% |
| VII sign fit | 1,447,526 | 87.60% | 3,791 | 99.738% |
| VII sign fit plus repeatability check | 1,376,899 | 83.33% | 1,276 | 99.907% |

The sign fit removed 13.17% of accepted errors while retaining more
tiles overall. The repeatability check produced a larger 70.77% reduction
relative to VI, mostly through abstention. The transitions below are
relative to the same original decisions. No previously accepted hit
became an accepted miss under either policy.

| Outcome | Sign fit | With check |
|---|---:|---:|
| Original miss corrected and accepted | 483 | 483 |
| Original miss withheld | 95 | 2,609 |
| Original miss still accepted and wrong | 3,788 | 1,274 |
| Newly accepted miss | 3 | 2 |
| Original accepted hit withheld | 821 | 68,890 |
| Newly accepted hit from previously withheld tiles | 6,468 | 6,425 |

### At equal coverage

**Prefer the sign fit on this benchmark.** The check ranks tiles less
effectively than the sign fit alone. In the difficult 90° subset, take
the same number of highest-scoring tiles for each method as the check
keeps at its 90% cutoff. The table gives the number of accepted errors.
The 85° subset had no accepted errors or abstentions in any method.

| Seed | Tiles kept at 90° | VI | VII sign fit | VII with check |
|---|---:|---:|---:|---:|
| 46 | 275,387 | 565 | 422 | 663 |
| 47 | 275,312 | 438 | 345 | 613 |
| Total | 550,699 | 1,003 | 767 | 1,276 |

The sign fit reduced errors by 23.53% relative to VI at this coverage.
The repeatability estimate measures separability in a hypothetical fresh
exposure. A particular observation can still strongly favor the correct
sign when typical separability is weak. This is a possible explanation for
the cost of imposing the check. The viewer lets you switch the paired counts between the two VII methods. It retains screened
maps and displays all three methods in the comparison table.

## How to read the comparison

We replay seeds 46 and 47, holding the Atlas VI dominant frequency and
its competition weight fixed. Each seed covers 826,200 three- and
four-wave tiles across 108 maps. The paired starting surfaces are excluded.
The 100 draws per cell are shared across conditions within a seed.
These are correlated replays of known failure cases. The model sees the
same single linear image, light and noise level as in [Atlas V](confidence.md).
The repeatability check uses a predicted image computed from that fit.
No second observation enters the estimator.

An accepted hit requires score ≥0.90, exact dominant vector, amplitude
within 20% and wrapped phase error ≤15°. A correction moves an accepted
miss to an accepted hit. Withholding an accepted miss removes an error
from the accepted set even if the estimated coefficient remains wrong.
We also count formerly withheld or correct tiles that become accepted
misses. A sign reversal by itself earns no credit.

## Sign inference

[The solver](../bench/reconstruction/signs.zig) only revisits primaries
with zero linear shading response. Atlas VI already optimizes the two
signs. A possible failure is an interaction between real waves getting
fitted as an extra surface wave. That can distort the relative residuals
of the two sign fits.

1. Start with both nonlinear solutions on the winning frequency set.
   For each companion whose fitted linear contrast is at most eight
   Fourier quadrature noise standard deviations under **either** sign,
   omit that companion and refit both signs. Include the reduced set
   only if both fits retain the primary as the tallest wave and stay
   in their original half-planes. This gives at most four sets per sign.
2. Weight the full set by its Gaussian likelihood. For each one-wave
   deletion add `log(1024) + log(477/3)` to its log likelihood. The first
   term is the BIC saving for two real parameters. The second is a
   sparsity prior using three companion slots in 480 search bins.
   This heuristic prior is a modeling choice. The candidate list comes
   from the same data, so these weights are approximate.
3. Sum weights within each sign using log-sum-exp. Choose the sign with
   larger total weight and its highest-weight fit. Divide the winning
   sign total by the sum over both signs to obtain s. Multiply by
   the original frequency weight w and the [local Fisher score](fisher.md)
   L recomputed on that fit. This gives the unscreened score wLs.
4. Render the fitted surface, flip the primary coefficient, and project
   the image difference away from the alternate fit's Jacobian columns.
   Divide the remaining norm by the read noise SD to obtain D. For two
   fixed signals with equal Gaussian noise and equal priors the probability
   of choosing the correct signal is Φ(D/2). Here the signals are fitted
   and the alternate is linearized. Use this as a repeatability estimate,
   not a guarantee. The screened score is `w L min(s, Φ(D/2))`.
   It can lower confidence but cannot change the geometry.

For an exactly symmetric surface the image is unchanged under reversal.
Both sign evidence and estimated repeatability then give ½. The test
suite exercises this case, both polarities of a crossed wave, removal of
a spurious companion and pass-through at nonzero linear response.

## Reproduce

Run from the repository root with Zig 0.16 or 0.17 and Python 3.10 or newer.

```sh
zig build test
zig build confidence -Doptimize=ReleaseFast -- --seed 46 --signed
zig build confidence -Doptimize=ReleaseFast -- --seed 47 --signed
python3 bench/reconstruction/paired.py zig-out/reconstruction/signed-*
python3 bench/reconstruction/sign_report.py zig-out/reconstruction/signed-*
```

The offline report compares Atlas VI, sign fitting and the repeatability
check. The paired table and paired maps use a fixed 90% cutoff. The
selector controls the separate accuracy and coverage views for the screened
score. The CSV retains both transition matrices, with `raw_` marking
unscreened outcomes. Each trial stores Atlas VI under `previous`, the
final result under `estimate`, and sign diagnostics under `audit`.
The [comparison script](../bench/reconstruction/sign_report.py) verifies
the CSV counts and ranks the original scores at matched coverage within
each 90° sweep, splitting cutoff ties proportionally. This is a retrospective
ranking comparison, not a new threshold validated on unseen data.
