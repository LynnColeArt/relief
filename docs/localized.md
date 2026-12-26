# How many depth samples does a small ridge need?

At image noise σ = 0.01, a two-pixel packet passed both recovery tests
on 18 of 20 fresh surfaces with eight depth readings. A ninth brought
that to 19/20, or **0.88% coverage** of the 32 × 32 tile. The last
surface still failed inside the feature at 20 readings. Its whole-tile
score was 99.62%.

![Localized recoverability atlas with the two-pixel packet selected](localized.png)

## What the scores measure

Let the true surface be a target packet f plus a broader packet. Remove
one global constant from the reconstruction error, giving e. The feature
region R is the disk within two Gaussian standard deviations of the true
target center, clipped to the tile. Compute

$$
S_{tile}=1-\frac{\sum e^2}{\sum (z-\bar z)^2},\qquad
S_{local}=1-\frac{\sum_R e^2}{\sum_R f^2}.
$$

A pass requires **both ≥ 0.99**. These scores measure squared error.
The local test includes background reconstruction error in the disk and
allows no additional offset. It tests the final surface, leaving the
decomposition itself unscored. Only the evaluator sees f and R.

## Fixed budgets

Peak predictive variance sampling, 20 paired surfaces per cell. The first
three numeric columns give the first common budget at which all 20 passed
on development surfaces. The last three show independent seeds. Dashes
mean no common budget through 20. Scores can fall after a noisy reading.

| Width (px) | σ .005 | σ .010 | σ .020 | Fresh .005 | Fresh .010 | Fresh .020 passes at 20 |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 3 | 10 | — | 0 | 10 | 18/20 |
| 8 | 4 | 9 | — | 4 | 10 | 19/20 |
| 5 | 5 | 12 | — | 2 | — | 19/20 |
| 3 | 5 | 8 | — | 4 | — | 17/20 |
| 2 | 3 | 8 | — | 3 | — | 16/20 |
| 1.5 | 2 | 8 | — | 4 | 10 | 16/20 |

At σ .010 the first budgets passing at least 19/20 fresh surfaces were
8, 10, 10, 9, 9 and 8 in descending width order. Trial 1009 accounts
for the three remaining misses at 20. The solver fitted three components
on each of those two-component surfaces. Inspect this trial with the
fresh cohort selected in the offline atlas.

- At width 1.5 and σ .010 every development image cleared the global
  threshold without depth. Only 1/20 passed both. A whole-tile criterion
  becomes increasingly forgiving as the target shrinks.
- At width 2 and σ .020, 20 adaptive readings passed 12/15 matched
  development cases against 0/15 for uniform sampling without replacement.
  Changing the target's vertical frequency to 2 passed 15/15 by 17 readings.
- At σ .020, 14 of 17 development failures at 20 readings had only
  one fitted component. Depth refines a fixed component count here.
  Reopening discovery on structured depth residuals is a promising next test.

## Model and acquisition

In centered pixel coordinates x, let r = x/32. Each packet is

$$
E=\exp(-\|x-c\|^2/(2w^2)),\quad
\theta=2\pi(k^Tr+\tfrac12 r^THr),\quad
f=E(a\cos\theta+b\sin\theta).
$$

The Zig kernel `reconstruction.waves.evaluatePackets` returns the summed
height and slopes followed by their 10 analytic derivative triples per
packet. The order is a, b, u, v, Hxx, Hxy, Hyy, cx, cy, log w.
Spatial derivatives include the envelope term −(x−c)f/w². This term
can make a transverse carrier visible even under 90° lighting.

The [NumPy driver](../bench/reconstruction/localized.py) starts flat.
It correlates the shading residual with windowed sine and cosine slope
responses at 87 centers and scales using FFTs. The three strongest
separated proposals seed joint damped least squares. Add a packet if the
regularized, noise-weighted sum of squares drops by more than 34, up to
five packets. Centers stay within ±16 pixels, widths within [1,32],
and phase curvature coefficients have independent unit Gaussian priors.
Carrier frequencies are constrained below Nyquist across the tile.
If no proposal qualifies, the driver returns an empty acquisition path.

Near-transverse modes (|v| < 0.4) get individual sign-flipped alternatives.
After each reading the driver refits the alternatives, eliminates the
unknown depth offset and averages with relative likelihood weights.
The baseline samples maximum predictive variance. The regional rule
compares whole-tile risk with integrated variance divided by estimated
packet energy in each fitted disk. It targets the highest-risk region.
For centered mixture covariance C and a candidate contrast d (candidate
minus the mean of n sampled sites), the expected reduction score is

$$
\frac{\|(Cd)_R\|^2}{d^TCd+\sigma_d^2(1+1/n)}.
$$

The first sample establishes a datum at peak variance. Later scores use
low-rank covariance factors. This is a Gaussian approximation to the
mixture. The regional rule brought the five-pixel development budget
at σ .010 from 12 to 8, but increased the two-pixel budget from 8 to 9.

Automatic stopping uses estimated risk ≤ 0.0025 initially or twice in
succession. Fixed-budget trials continue past that signal. At width 2 and
σ .010 the baseline stopped after 10.05 readings on average on fresh
surfaces, with 19/20 joint passes. At σ .005 it stopped immediately on
all 20 and only 14 passed both tests. The regional rule can also be
conservative, using the full budget on all broad 12-pixel development
surfaces at σ .010 despite 20/20 passing at ten. Neither risk estimate
certifies recovery.

## Scope and reproduction

The [renderer](../bench/reconstruction/local_trials.py) draws independent
phases, centers in [−7,7]² and Hessian entries in [−0.75,0.75]. The
target has amplitude 0.36 and frequency (4 ± 0.4, 0). The second packet
has amplitude 0.19, width 12 and frequency (1 ± 0.4, 3 ± 0.4).
Uniform offsets are continuous. Lighting is calibrated at 90° azimuth
and 45° tilt with Lambertian albedo 0.6. Gaussian depth noise has
σ = 0.005. Shrinking width changes energy and slope together. The
measured budgets apply to these synthetic scenes and this solver.
Twenty trials per condition give limited precision, and the paired
widths reuse scenes and noise. These are empirical budgets, with no
claim of a theoretical minimum or performance on natural photographs.

Run from the repository root on Linux with Zig 0.16 and NumPy.

```sh
zig build install-design -Doptimize=ReleaseFast
export OPENBLAS_NUM_THREADS=1
python3 -s bench/reconstruction/verify_localized.py
python3 -s bench/reconstruction/local_report.py
# Optional full sweep writes fresh CSVs under zig-out
python3 -s bench/reconstruction/local_trials.py
```

The report reads the archived [baseline and controls](../bench/results/packets.csv)
and [regional runs](../bench/results/packet-local.csv), replays the displayed
examples and writes zig-out/localized.html and zig-out/packet-summary.csv.
The archive holds 1,295 trajectories, each with 21 budgets. IDs 0–19
are development seeds and 1000–1019 are fresh. The two controls use
the first 15 seeds. The regional fresh sweep covers four widths at σ .020.
