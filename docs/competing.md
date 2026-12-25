# Atlas VI · Competing hypotheses

Can the image itself overturn a confident choice of the wrong dominant wave?
[Atlas V](confidence.md) committed to the largest preliminary height. At
90° the true dominant wave can disappear from that list when its second
harmonic falls just below the detection threshold. A visible companion
can then win with a very precise height estimate. Its local uncertainty
says little about the omitted wave.

## What changed at 90% confidence?

Across both seeds **5,287 of 9,653 accepted failures disappeared (54.77%)**.
Of those, 3,192 became accepted hits. Another 2,095 fell below the cutoff,
including 1,680 whose new geometry actually passed the hit test.
Coverage moved from 87.32% to 87.27%. Accuracy among retained estimates
reached 99.70%.

![Paired decisions across seed 46 and corrected errors on one three-cycle map](competing.png)

| Seed | Old errors | Corrected and kept | Withheld | Still wrong and kept | New errors | Reduction |
|---|---:|---:|---:|---:|---:|---:|
| 46 | 5,495 | 1,878 | 1,206 | 2,411 | 0 | 56.12% |
| 47 | 4,158 | 1,314 | 889 | 1,955 | 0 | 52.98% |

Every one of the 1,433,222 previously accepted hits remained an accepted
hit. An additional 1,191 previously withheld trials became accepted hits.
The old predictions were checked against the archived Atlas V trials.
Both seeds were used in Atlas V, so this is a paired replay of a known
failure mode. Each seed reuses 100 draws across the grid. The 826,200
added-wave tiles per seed exclude repeated baselines and are correlated.

**The gain is concentrated in one regime.** At 90° with the three-cycle
target, accepted errors fell from 3,729 to 645 and from 2,806 to 603.
Error counts for four and five cycles were unchanged. Neither method
made any accepted errors at 85°. For the previously highlighted cell
with B = (1,3), fixed height and added (−2,3), seed 46 went from 25/33
to 25/30 correct among accepted fits. Three errors were withheld, and
five survived. The sweep average hides this local weakness.

All 5,292 previously accepted wrong-frequency estimates now have the
correct frequency. Five of those still fail the signed-height test at
high confidence. All 4,366 remaining accepted errors have the right
frequency. The dominant unresolved question is now how to discriminate
the signed coefficients when the frequency is correct.

The winner carried at least 99% of the normalized weight in every viable
added-wave fit, even though 622,395 trials had multiple viable fits.
These data show a benefit from finding and selecting a different frequency.
They offer little evidence about calibration when candidate weights are
close. The next experiment should deliberately include nearly equal
dominant waves and model mismatch.

## Paired experiment

Both methods receive exactly the same noisy 32 × 32 image and calibration.
The original fit runs once and participates in the competition. Each fit
is scored against hidden geometry only after inference. A hit requires
the exact dominant frequency, amplitude within 20% and phase within 15°.
At a fixed score of 0.90 or higher the decision is either correct or
wrong. All other outputs, including missing estimates, are withheld.

The [viewer](../bench/reconstruction/blind.html) shows a transition table
with the original decision in each row and the new decision in each column.
Choose the whole sweep or one map. Four paired maps show original errors,
corrected errors, errors withheld and final errors. These counts always use
0.90. The adjustable cutoff controls the separate coverage and accuracy
views for the new estimator.

## Inference

The [Zig implementation](../bench/reconstruction/confidence.zig) exposes
`compete(image, light, sd)`. It uses the same calibrated, periodic,
constant-albedo Lambertian model as Atlas V. No frequency list, number of
waves, phase or oracle target enters the fit.

1. Keep the Atlas V proposal and its original thresholds. If there is
   no initial proposal, abstain. If the first proposal is a lighting
   null, also try the largest preliminary height with a nonzero linear
   response.
2. Search the non-aliased even harmonics of lighting-null frequencies.
   Allow amplitudes down to three Fourier quadrature noise SDs instead of
   six. Keep the two strongest by observed harmonic power, excluding
   duplicate dominant vectors from the final list. There are at most
   four distinct candidates.
3. For each candidate, start from the original spectrum. Subtract its
   rendered nonlinear signal, discover companions, optimize the joint
   fit and prune weak companions. Fit both signs of a null primary.
   Discard fits whose proposed dominant wave is overtaken by a companion
   or whose nuisance elimination fails.
4. For a fit with m waves, N = 1024 pixels and winning sign residual
   sum of squares R, assign log weight

   ```text
   L = −R / (2σ²) − m log N − log(2s)     for two signs
   L = −R / (2σ²) − m log N               for one sign
   ```

   The model-size term is the Bayesian information criterion penalty
   for 2m real coefficient parameters in log-likelihood units. For two
   signs, s is the normalized likelihood of the better sign. Averaging
   both likelihoods with equal prior mass gives the factor 1/(2s).
   This avoids giving an automatic advantage to a sign tie.
5. Normalize the weights by subtracting the maximum before exponentiating.
   Return the highest-weight fit. Its confidence is the product of its
   normalized weight, sign weight and local Fisher score. Since distinct
   proposals predict mutually exclusive dominant frequencies, only the
   chosen frequency contributes to its exact-frequency success score.
   Two equally weighted candidates cap confidence at 50%.

This is an approximate comparison over a short, data-dependent list.
It uses one fitted companion set per dominant proposal and assigns equal
prior weight to the candidates. It ignores alternative companion sets for
the same primary, the cost of searching frequencies and unmodeled surfaces.
The evidence weights are heuristic. The experiment changes both proposal
generation and selection, so a gain cannot be attributed to the weighting
formula alone.

## Reproduce

From the repository root with Zig 0.16.0 and Python 3.10 or newer, run

```sh
zig build test
zig build confidence -Doptimize=ReleaseFast -- --seed 46 --compete
zig build confidence -Doptimize=ReleaseFast -- --seed 47 --compete
python3 bench/reconstruction/paired.py zig-out/reconstruction/competing-*
python3 bench/reconstruction/calibration.py zig-out/reconstruction/competing-*
```

Omit `--compete` to run the single-fit experiment. Each run writes a
standalone report, phases, manifest, summary CSV and trial JSON lines.
In competition mode each trial records the original result, number of
other viable fits and winning weight under `previous`. The nine extra
CSV fields use `old_new` order with states `low`, `miss` and `hit`.
