# Recoverability atlas III · When does complexity help?

The [two-wave experiment](joint-refinement.md) showed that an oblique
companion can reveal the sign of a target hidden from the linear inverse.
This experiment adds another wave and asks three separate questions.

- Does the **same target** become easier to recover?
- Can we still recover **every original wave**?
- Can we recover **all waves**, including the addition?

```sh
zig build complexity -Doptimize=ReleaseFast -- --seed 41
zig build complexity -Doptimize=ReleaseFast -- --seed 42
```

Open the printed HTML file. [Atlas IV](fisher.md) adds prediction to this report.
Choose **Measured gain** to reproduce the earlier map. Its default conditions use a 90° light azimuth,
B = (1, 3), fixed companion height variance and searched companion
frequencies. Compare (5, 2) and (0, 1) on the map. Then switch to three
→ four waves and try the fixed RMS slope control.

![Paired improvements and losses when adding a third wave](complexity.png)

## What the paired sweeps show

These are hits per 100 trials at 90° with the same target A = (4, 0).
Companion frequencies are searched. B = (1, 3) unless indicated. The
three-wave starting surface also contains D = (−1, 5).

| Transition | Added vector | Control | Target, seed 41 | Target, seed 42 | All after, seed 41 |
|---|---|---|---:|---:|---:|
| 2 → 3 | (5, 2) | Fixed height variance | 47 → 100 | 47 → 100 | 100 |
| 2 → 3 | (5, 2) | Fixed RMS slope | 47 → 100 | 47 → 98 | 91 |
| 3 → 4 | (5, 2) | Fixed height variance | 36 → 100 | 36 → 99 | 96 |
| 3 → 4 | (5, 2) | Fixed RMS slope | 18 → 93 | 18 → 89 | 74 |
| 2 → 3 | (0, 1) | Fixed height variance | 47 → 18 | 47 → 23 | 17 |
| 2 → 3, B = (5, 3) | (1, 3) | Fixed height variance | 100 → 31 | 100 → 25 | 31 |

For the default 77 additions, 54 improved target recovery and eight
worsened it under the panel-wise test below. The other 15 were inconclusive.
At fixed RMS slope, 41 improved and 14 worsened on seed 41. For three → four
at fixed RMS slope, 46 of 76 improved and six worsened. At 85° the target
already had direct contrast and every baseline scored 100, leaving no
room for improvement under the chosen threshold.

The last row illustrates a frequency collision. B minus A is exactly
(1, 3), the new companion vector. The added fundamental shares a bin
with an interaction term. Even supplying all vectors gave 31 hits in
seed 41. The solver withheld the target in 67 trials. This example is
consistent with interference between the fitted coefficients. It does
not establish that every collision makes recovery impossible.

## Why orientation matters

At 90°, let A vary only along x and let U be the sum of all companions.
The exact unclipped diffuse response with 45° tilt is

$$
I=\frac{\rho(1+U_y)}{\sqrt{2}\sqrt{1+A_x^2+2A_x U_x+|\nabla U|^2}}.
$$

The sign of A enters through the product with the companions' horizontal
slopes. The vertical slopes supply direct signed contrast for the companions.
An added wave with zero horizontal frequency cannot contribute directly to
this product. With a fixed budget it can also dilute the existing oblique
signal. A wave with both components can add new evidence at sum and
difference frequencies. Blur, overlap and noise determine how much survives.

## What stays fixed

A has peak height 0.2 in pixel pitches. All vectors are integer cycles per
32 × 32 tile. B ranges over (0, 3), (1, 3), (5, 3). The new vector has
horizontal frequency −6 to 6 and vertical frequency 1 to 6, excluding
duplicates of B and D when present. Illumination azimuth is 85° or 90°.
The [reference camera](../bench/reconstruction/periodic.zig) uses analytic
gradients before shading, albedo 0.6, separable binomial blur and independent
Gaussian read noise of standard deviation 0.00125.

Let m be the number of companions, with vectors $k_j$ and equal peak
height h within each exposure. Orthogonality of distinct Fourier bins
gives height variance $mh^2/2$ and mean squared gradient
$h^2(2\pi/32)^2\sum_j|k_j|^2/2$. Three comparisons separate different
effects.

| Control | Companion height h | Interpretation |
|---|---|---|
| Fixed amplitude | $0.01$ | Adds a wave without changing existing heights |
| Fixed variance | $0.01/\sqrt m$ | Redistributes B's original height variance |
| Fixed RMS slope | $0.01\lVert k_B\rVert/\sqrt{\sum_j\lVert k_j\rVert^2}$ | Redistributes B's original mean squared gradient |

In the last two controls, existing companion heights are rescaled. A and all
shared phases remain fixed. Neither control holds the full shading spectrum
constant. The effect is conditional on how the budget is distributed.

## Estimation and inference

The solver gets the target **frequency**, number of waves and calibration.
It never gets true amplitudes or phases. In search mode it chooses the
strongest remaining Fourier bins with positive vertical frequency, excluding
Nyquist. This assumes all companions vary vertically. Supplied mode gets
all vectors. If the selected sets coincide, both use the same fit.
The [generalized Gauss–Newton solver](../bench/reconstruction/joint.zig)
fits four, six or eight real coefficients per exposure. At 90° it tests
opposite target signs seeded by the second harmonic. It withholds A when
the two squared residuals differ by less than twice log(9) noise variances
or every fitted companion has zero horizontal frequency. No other exposure
is an input to a fit.

A hit requires the true bin, amplitude within 20% and wrapped phase error
at most 15°. A withheld coefficient misses. A reported sign reversal
exceeds 90° absolute phase error. The first gain and first loss are
selected illustrations. Trial one has no outcome filter.

A panel uses the same 100 draws of noise and phases for its baseline and
every addition. Draws are shared across panels as well. There are 2,754
paired conditions per seed, each scored by both methods. Pooling them as
independent observations would overstate precision. For gains g and losses l,
the net change in percentage points is g − l. The two-sided exact McNemar
test doubles the smaller binomial tail conditional on g + l, capped at one.
The viewer applies Bonferroni correction across 77 or 76 additions within
one selected panel and estimator. It does not correct across every possible
view. The CSV stores unadjusted probabilities. The second seed repeats
the grid with different phases and noise.

The [runner](../bench/reconstruction/complexity.zig) writes an offline
report, manifest, phase table, CSV and JSONL. Each JSONL record holds a
configuration, a nullable added vector and 100 trial pairs ordered by
method as supplied then searched. A null addition identifies the reusable
baseline. Outcomes include the target coefficient and hit flags for the
target, original set and entire surface. These measurements cover synthetic
periodic surfaces with known model order. Unknown target frequencies,
off-grid texture, varying albedo and photographic validation remain open.
