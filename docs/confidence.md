# Atlas V · How much can one image tell us?

At 90° the tallest wave has **zero linear shading response**. On two
sweeps the estimator recovered its signed height on 89.89% and 91.01% of
tiles. Requiring a score of at least 0.90 kept about three in four tiles
and raised accuracy among those retained to **98.22% and 98.65%**.

![Default 90 degree panel, four cycles, three waves, fixed companion variance](confidence.png)

The screenshot shows one of 108 panels. The tables below pool individual
tiles. In the interactive report, switch the map between confidence, hit
rate, their difference, and accuracy or coverage at your chosen threshold.
Select a cell to compare it with its paired baseline and inspect trial one.

## What is hidden?

[Atlas IV](fisher.md) uses the known surface to forecast how adding a
wave changes recovery across repeated exposures. Here the prediction is
made on **one exposure**, before scoring. The question is whether its
tallest recovered wave has the right frequency, amplitude and phase.
These experiments have different outcomes and their AUCs measure different tasks.

The [estimator](../bench/reconstruction/confidence.zig) receives only the
32 × 32 linear intensity samples, the light and the read noise standard
deviation. The constant albedo (0.6), separable binomial blur, orthographic
Lambertian model and prior of at most four periodic integer-frequency
waves are built in. No target vector, wave count, coefficient, paired
exposure or draw index is supplied. No score is learned from labels.

The [harness](../bench/reconstruction/blind.zig) varies the target vector
and height together, using (4,0) at 0.20 from Atlas IV, (3,0) at 0.16
and (5,0) at 0.24. This tests transfer to different targets but confounds
frequency and amplitude. All benchmark targets are horizontal in frequency
space. A rotated unit test also exercises a nonhorizontal target.

Each target crosses light azimuths 85° and 90° at 45° tilt, starting
companions (0,3), (1,3) or (5,3), optional extra (−1,5), and the three
[companion budgets](complexity.md) for fixed height, height variance or
RMS slope. Add one distinct vector from −6…6 by 1…6. Gaussian read noise
has SD 0.00125. Each seed gives 8,262 cells × 100 trials. The 10,800
paired baseline exposures are excluded from pooled results. The same
100 phase and noise draws are reused across conditions within a seed.
The tiles are correlated, so these counts cannot justify ordinary
independent-trial error bars.

A hit requires the exact target vector in the canonical half-plane,
amplitude within 20% of truth and wrapped phase error at most 15°.
A wrong frequency or missing estimate is a miss. Missing estimates
receive zero confidence. A tied sign gets a deterministic choice when
scoring all trials and is withheld at the 90% cutoff. Success says
nothing about the accuracy of the other waves.

## Results

| Seed and light | Hit rate | Mean score | Coverage ≥0.90 | Accuracy retained | Brier | ECE (points) | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 46, both | 94.94% | 95.45% | 87.28% | 99.24% | .0332 | .511 | .942 |
| 47, both | 95.50% | 95.48% | 87.36% | 99.42% | .0297 | .139 | .948 |
| 46, 90° | 89.89% | 90.91% | 74.55% | 98.22% | .0664 | 1.022 | .877 |
| 47, 90° | 91.01% | 90.95% | 74.73% | 98.65% | .0595 | .277 | .891 |
| Either, 85° | 100% | 100% | 100% | 100% | 0 | 0 | undefined |

Every 85° target passed under these imaging conditions, even though
the estimated wave count was sometimes wrong. The 90° subset gives
the more informative ranking test. The Brier score is mean squared
probability error. For scale, a constant forecast equal to the observed
90° prevalence would score .0909 and .0818. ECE averages the absolute
gap between confidence and hit rate in 20 equal-width bins, weighted by
bin population. ROC AUC measures how often a hit outranks a miss,
giving half credit for ties.

### Where does confidence fail?

| Target at 90°, seed 46 | All hits | Coverage ≥0.90 | Accuracy retained | ROC AUC |
|---|---:|---:|---:|---:|
| (3,0) | 85.27% | 64.00% | 95.77% | .781 |
| (4,0) | 91.79% | 77.94% | 99.22% | .935 |
| (5,0) | 92.60% | 81.72% | 99.18% | .946 |

The weakest target accounts for all 3,089 accepted wrong-frequency
estimates in seed 46, over half of 5,495 accepted misses. Small pooled
calibration errors can hide large local errors. For example, select
three cycles, three waves, 90°, B = (1,3), fixed height, added (−2,3).
Only 25 of 33 retained estimates passed. This cell was picked after
inspection and its sample is small.

## Constructing the score

1. Search 480 nonredundant Fourier bins excluding DC and Nyquist lines.
   Require magnitude of at least five quadrature noise SDs, where one
   SD is √2 σ / 32. Rank primary candidates by estimated height. A null
   direction can seed from an even harmonic at six SDs via the quadratic
   response, with a slope limit of one.
2. Subtract the primary's nonlinear response and take up to three
   remaining linearly visible peaks by power. Jointly fit complex
   coefficients with the analytic shading Jacobian. Drop the weakest
   companion below three SDs of fitted linear contrast and refit until
   stable. Reject a primary overtaken in height by a companion.
3. For a primary with zero linear response, optimize both signs and
   choose the smaller residual sum of squares. With equal initial odds
   the relative likelihood weight of the winner is
   `s = 1 / (1 + exp(−|SSE₊ − SSE₋| / (2σ²)))`. A tie gives ½.
   Use s = 1 when the linear response is nonzero.
4. Evaluate the undamped information matrix `F = JᵀJ / σ²` at the fit.
   Partition coordinates into primary a and companions b. Take the
   smaller eigenvalue λ of `Faa − Fab Fbb⁻¹ Fba` using the shared
   [Schur elimination](../bench/reconstruction/fisher.zig). A failed
   nuisance elimination yields no estimate. Zero information yields
   zero local confidence.
5. With fitted complex height z, choose radius r = |z| / 6. Inside that
   disk the true magnitude is at least 5|z| / 6, hence relative error
   is at most 1/5. Phase error is bounded by arcsin(1/6), below 15°.
   Under a local two-dimensional Gaussian approximation, the probability
   inside this disk is at least `1 − exp(−λr² / 2)`. Multiply by s.

The product is a heuristic conditional on the selected frequencies.
It ignores competing frequency sets and uses optimized likelihoods
without integrating over nuisance parameters. A confidently fitted
wrong frequency can therefore pass. The next useful test is to compare
competing frequency sets under camera mismatch, including off-grid
frequencies, uncertain light and spatially varying albedo. These numbers
do not establish calibration on photographs.

## Reproduce

With Zig 0.16 or 0.17, run from the repository root.

```sh
zig build test
zig build confidence -Doptimize=ReleaseFast -- --seed 46
zig build confidence -Doptimize=ReleaseFast -- --seed 47
python3 bench/reconstruction/calibration.py zig-out/reconstruction/confidence-*
```

Each run prints the path to its self-contained report. The same directory
contains the manifest, phases, cell summary CSV and trial JSON lines
including fitted coefficients, sign weight, local score and hit label.
The optional standard-library Python script pools trials by angle and
target. An asterisk denotes all values of that dimension.
