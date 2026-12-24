# Recovering signed relief at 90° illumination

Open the HTML path printed by the first command. The default cell shows
a 40× height ratio with light at 90° and B = (5, 3). Compare it with
B = (0, 3) in the same row. Both contain a strong second harmonic of A.
Only the oblique wave supplies evidence for A's sign.

```sh
zig build crossed -Doptimize=ReleaseFast -- --seed 41
zig build crossed -Doptimize=ReleaseFast -- --seed 42
```

![Paired 90-degree sweep with true and fitted heights](joint.png)

## What changed

In the [crossed-wave experiment](crossed-waves.md), the original three
methods each use a linear inverse for at least one wave. They never recover
both signed waves at 90°. The [joint solver](../bench/reconstruction/joint.zig)
uses the measured tile, calibrated lighting, albedo, sensor response and
noise level. It gets no true frequencies, heights, phases or solo exposure.

A trial requires both correct frequencies, each amplitude within 20% of
truth and each wrapped phase within 15°. A passing cell requires at least
90 successes in 100 trials. Every row below tests 143 cells at 90°.

| A/B | Passing cells, seed 41 | Joint hits / 14,300 | Passing cells, seed 42 | Joint hits / 14,300 |
|---:|---:|---:|---:|---:|
| 1× | 0 | 0 | 0 | 0 |
| 20× | 78 | 10,284 | 78 | 10,355 |
| 40× | 105 | 11,885 | 106 | 11,866 |

B stays at 0.01 pixel pitches. Increasing A strengthens its second
harmonic and the interaction signal. Equal heights in this experiment mean
two very shallow waves. The zero result there is specific to this sensor,
thresholds and estimator. Seed 41 informed candidate selection. Seed 42
checks new phases and noise on the same grid, with no new surface families.

For a separate sign audit, count a sign decision as wrong if the fitted
complex A coefficient has a negative real inner product with truth (phase
error over 90°). At 40× the solver chose a sign 12,020 times on seed 41
and got 47 wrong. Seed 42 gave 33 wrong out of 12,008. At 20× these counts
were 74 of 10,506 and 59 of 10,589. The remaining trials include abstentions
and failures to form a candidate. Sign alone is a weaker test than signed
geometry, which also requires both frequencies and accurate amplitudes.

At 40× on seed 41, the count of passing cells changes with azimuth.

| Azimuth | Cancellation | Joint refinement | Trials rescued | Trials lost |
|---|---:|---:|---:|---:|
| 0° | 116 | 123 | 265 | 130 |
| 30° | 105 | 113 | 396 | 81 |
| 45° | 104 | 113 | 312 | 31 |
| 75° | 110 | 111 | 255 | 58 |
| 85° | 116 | 117 | 180 | 25 |
| 90° | 0 | 105 | 11,885 | 0 |

The last two columns compare identical mixed exposures. Lower image error
need not improve geometric accuracy. For example, at equal heights and 0°
the passing count dropped from 125 to 124.

## Why an oblique wave can carry the missing sign

Use A varying along x, B varying along an arbitrary direction and
$g=(A_x+B_x,B_y)$. With 45° tilt and 90° azimuth, unclipped shading is

$$
I=\frac{\rho}{\sqrt 2}\frac{1+B_y}
{\sqrt{1+A_x^2+2A_x B_x+B_x^2+B_y^2}}.
$$

The numerator is insensitive to A. The denominator contains $2A_x B_x$.
Reversing A changes that term, and B's y derivative can anchor B's own sign.
Three cases explain the pattern in the map.

- If B varies only along y, $B_x=0$. Flipping A alone gives exactly the
  same image. The vertical center column cannot resolve the sign.
- If B varies only along x, $B_y=0$. Flipping both waves leaves the whole
  image unchanged. The bottom row retains a global sign ambiguity.
- With oblique B, the interaction contributes at sum and difference
  frequencies. It may still be attenuated by blur, masked by noise or
  confused with a fundamental. The cross term permits discrimination
  without guaranteeing it.

## Solver

For fixed candidate vectors the unknowns are the real and imaginary parts
of two complex coefficients, with height $\Re(z_j e^{i k_j\cdot r})$.
The solver jointly minimizes squared intensity residuals across 1,024 pixels.
It normally starts from cancellation. For a directional null it also
examines the two strongest measured peaks for a second harmonic.

1. Require an even bin h with zero linear response and a visible companion
   peak p. Each must exceed or equal six quadrature noise standard deviations
   using $\sigma_r\sqrt{2}/32$. Halve h to obtain a candidate k.
2. With $c=-l_z$, the small-slope coefficient at $2k$ is approximately
   $D_{2k}=\rho c H(2k)|k|^2 z^2/4$. Take both square roots. Reject an
   initial peak slope at or above one. The approximation seeds the fit.
3. Test p and the in-band candidates $p\pm k$ because an interaction peak
   can exceed the true companion fundamental. Candidates require a nonzero
   linear response and at least three quadrature noise standard deviations.
   Initialize the companion by linear inversion and fit both signs.
4. Compare the best and runner-up squared residuals in units of read noise
   variance. Withhold the hidden coefficient for orthogonal fitted vectors
   or a gap below $2\log 9$. This heuristic compares fitted hypotheses.
   It is neither a calibrated probability nor a proof of uniqueness. If no
   such pair is available, refine the cancellation pair when both estimates
   exist, otherwise retain the original output.

For $t=L\cdot g-l_z>0$ and $d=1+|g|^2$, the analytic derivative is

$$
\nabla_g I=\frac{\rho}{\sqrt d}\left(L-\frac{t}{d}g\right).
$$

For clipped pixels use zero derivative. Differentiate the two sine and
cosine bases, then apply the periodic binomial blur to all four derivative
columns and the predicted image. Solve the 4 × 4 Gauss–Newton system by
Cholesky with relative diagonal damping of 1e−8. Stop after six steps, a
step norm below 1e−8, a failed factorization or a non-improving proposal.

## Reading the output

The schema 3 report retains the earlier comparison columns and adds a
`refined` row. `refined_both_found` counts correct bin pairs independently
of sign. `sign_decided` and `sign_ambiguous` count calls to the multi-start
comparison. Their sum excludes ordinary refinements and fallbacks.
`refined_rescued` and `refined_regressed` compare full joint hits with
cancellation. These diagnostics repeat across the four rows per cell.
The solo score uses ordinary one-peak search. In JSONL, `refined.gap` is
null when no sign competition ran. A withheld coefficient is null and
contributes zero to the displayed height. Sensor contrast is for display only.

The experiments use periodic integer frequencies and matched calibration.
Off-grid modes, unknown materials, unknown light and arbitrary photographs
remain untested.
