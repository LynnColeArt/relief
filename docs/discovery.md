# Discovering the missing waves

All **60 previously failed fourth-wave trials** crossed 99% height R².
The image search selected the exact four frequencies in all 60 without
receiving a component count. The older [adaptive experiment](adaptive.md)
limited every hypothesis to three frequencies. Here we start flat.

![Each original stopping score paired with the new score](discovery.png)

| Image noise σ | Old model at stop | Discovered, image only | Discovered, original stop | Confirmed stop | Mean final R² | Worst final R² |
|---|---:|---:|---:|---:|---:|---:|
| 0.005 | 0/30 | 30/30 | 30/30 | 30/30 | 99.976% | 99.929% |
| 0.030 | 0/30 | 20/30 | 29/30 | 30/30 | 99.811% | 99.507% |

The lower-noise runs used no depth. At σ = 0.03, 17 runs used five
readings and 13 used six. Six sites cover 0.586% of this 32 × 32 tile.
The scores measure 1 − Var(error)/Var(truth), ignoring only a constant
offset. No rescaling, sign adjustment or phase alignment is allowed.

The extra confirmation was chosen after examining the original trials.
Discovery alone under the previous stopping rule resolved 59/60. The
last failure had the right frequencies but inaccurate coefficients.
We kept the new rule fixed for a subsequent 100 fourth-wave trials
(indices 2000–2049 at each noise level). All passed, with 0 and 5.32
readings on average respectively. The lowest R² was 99.276%. These
draws change phases and sensor noise while preserving frequencies.

## Model selection

The [research estimator](../bench/reconstruction/discovery.py) receives
only the calibrated image, known positive image noise σ and a point-depth
callback. It assumes periodic sinusoids from the same 457-frequency
dictionary as the expansion experiment, with transverse frequencies 1–7
and oblique horizontal frequencies 1–15 and nonzero vertical frequencies
−15…15. The default maximum of 16 modes bounds the search and raises an
error on overflow. A flat image with no accepted proposal yields no model.

1. Compute the residual of diffuse shading and its derivatives with
   respect to the two slopes. For a potential frequency, let A be the
   two intensity Jacobian columns for its cosine and sine coefficients.
   The [Zig projection](../src/solver/design.zig) computes the least
   squares increment u = (AᵀA)⁻¹Aᵀr and predicted residual reduction
   uᵀAᵀr. It skips ill-conditioned pairs. Each pair costs O(N) time
   and O(1) extra space. The NumPy driver materializes a batch of pairs.
2. Refit all coefficients for the top two new proposals using damped
   Gauss–Newton. At every search step also try reversing each transverse
   mode separately before computing proposals. The sign can change which
   other frequencies are visible in the residual.
3. A transverse slope is invisible at first order on a flat sheet.
   Seed both signs from the strongest even column-mean residual harmonic
   while no transverse mode is present. Compare unrestricted growth with
   a second search that tries this harmonic first. Otherwise an interaction
   frequency can win early and block its parent.
4. Minimize image residual sum of squares plus λ per mode, with
   λ = 2σ² log(457/0.001). Add only if the refitted improvement exceeds
   λ. After each addition, repeatedly try removing each mode and accept
   the best deletion that lowers penalized cost. The penalty comes from
   the two-degree-of-freedom Gaussian tail and a dictionary union bound
   for a single fixed linearization. Repeated nonlinear searches and
   correlated residuals preclude interpreting 0.001 as a calibrated
   false discovery rate.
5. Choose the lower penalized objective. Refit sign alternatives and
   compute covariance over the selected coefficients. The [depth
   sampler](../bench/reconstruction/adaptive.py) now accepts arbitrary
   coefficient counts and excludes the nuisance offset from shape risk.
   Accept immediately if image-only risk is ≤ 0.0025, otherwise require
   two successive estimates below that threshold. With no qualifying
   stop within the budget, return an undecided result. Normal execution
   stops querying immediately. Offline traces continue through 16 for
   comparisons.

Frequency discovery happens in the image stage. Subsequent measurements
update coefficient and sign uncertainty within the selected support.
They cannot repair missing frequencies. The calibrated lighting, known
albedo, integer grid and unshadowed analytic renderer remain strong
assumptions. Depth noise σ is 0.005 throughout.

## Controls

The search found the exact frequency sets and cleared 99% at its own
stop in all 60 three-wave, 60 five-wave and 60 six-wave trials. Each
family has 30 phases at each noise level. The added fifth and sixth
frequencies are (2,5) and (5,4), with amplitudes 0.08 and 0.07.
The original fourth component is (3,−2) with amplitude 0.06.

Changing only the fourth frequency and drawing 20 fresh trials per
frequency and noise level exposed the limit of image-driven discovery.
All 120 lower-noise cases passed. At σ = 0.03 all 120 stopped but only
65 passed. In this sweep the pass counts coincided with exact frequency
recovery. The first-order response weakens as the vertical frequency
approaches zero. A second purely transverse component must rely on
nonlinear interactions.

| Fourth frequency | σ = 0.005 | σ = 0.03 |
|---|---:|---:|
| (1,−1) | 20/20 | 0/20 |
| (3,1) | 20/20 | 5/20 |
| (6,2) | 20/20 | 20/20 |
| (2,−4) | 20/20 | 20/20 |
| (5,0) | 20/20 | 0/20 |
| (7,3) | 20/20 | 20/20 |

## Reproduce

Run from the repository root on Linux with Zig 0.16, NumPy and Matplotlib.
The report reads archived data. Re-running the suite writes fresh results
under zig-out. The verifier checks the old 1,020 archived scores and
risks against a replay, compares the live early exits with the recorded
ones, and checks Zig projections against NumPy least squares.

```sh
zig build test
zig build install-design -Doptimize=ReleaseFast
export OPENBLAS_NUM_THREADS=1
python3 -s bench/reconstruction/discovery_trials.py
python3 -s bench/reconstruction/verify_discovery.py
MPLBACKEND=Agg python3 -s bench/reconstruction/discovery_report.py
```

[Trial paths](../bench/results/discovery.csv) ·
[Changed frequencies](../bench/results/discovery-transfer.csv) ·
[Original failures](../bench/results/adaptive/adaptive-control.csv)
