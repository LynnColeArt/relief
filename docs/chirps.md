# Spatially varying frequency discovery

**Ridge direction mattered more than the amount of frequency variation
alone.** At image noise σ = 0.02 and D = 4, all 20 fresh bent-ridge
surfaces cleared 99% height R² from the image alone. Seven readings
sufficed for the mixed directions and ten for spacing changes alone.

### Fresh trials at σ = 0.02

Each row uses 20 paired surfaces. “First” means the smallest tested
fixed budget meeting that pass count. It is a retrospective measurement,
not a guarantee that an estimator knows when to stop.

| Variation | D | Image only | First 19/20 | First 20/20 | Mean automatic cost | Automatic passes |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 1 | 10 | 8 | 14 | 13.60 | 19 |
| Mixed | 2 | 10 | 5 | 9 | 13.25 | 20 |
| Mixed | 4 | 16 | 6 | 7 | 11.35 | 20 |
| Stretch | 4 | 10 | 8 | 10 | 13.60 | 20 |
| Bend | 4 | 20 | 0 | 0 | 9.80 | 20 |

Every automatic run stopped within budget. The same 99/100 passed when
scored only on the unmeasured pixels. These five conditions reuse 20
trial seeds. The bend result shows how much the conservative uncertainty
rule can overspend. One mixed D = 1 decision stopped too early.

### Development sweep

The table gives first 20/20 budgets with mixed directions. The explorer
shows every count from 0 through 20, including regressions.

| Image noise σ | D = 0 | D = 1 | D = 2 | D = 4 |
|---|---:|---:|---:|---:|
| 0.005 | 0 | 0 | 0 | 0 |
| 0.020 | 7 | 5 | 13 | 6 |
| 0.030 | 13 | None | 19 | 14 |

At σ = 0.03 and D = 1, 19/20 passed with 20 readings. At σ = 0.02 and
D = 2, 19/20 passed with just five. Single difficult surfaces can move
the all-pass boundary considerably.

For the first 15 trials at σ = 0.02, a spacing change at D = 1, 2 and
4 needed 7, 8 and 9 readings respectively for 15/15. Bending needed 8,
4 and 0. At D = 2 and 4 with mixed directions, random placement needed
6 and 8, adaptive placement 5 and 6. These are comparisons on identical
trial prefixes.

On the first ten mixed trials at σ = 0.02 the earlier continuous
stationary solver needed only two readings to pass all ten at D = 0.
Fitting the extra curvature parameters cost seven readings for the same
target. For each nonzero D the stationary solver had zero passes even
at 20 readings. The chirp solver passed all ten with four, four and two
readings at D = 1, 2 and 4 respectively.

![Chirps explorer with an adaptive reconstruction and the complete acquisition curve](chirps.png)

## Geometry and sampling

Each component has seven real parameters. In centered tile coordinates
r = ((x − 15.5)/32, (y − 15.5)/32) the phase and height are

    θ(r) = 2π(kᵀr + ½rᵀHr)
    z(r) = a cos θ + b sin θ
    k_local(r) = k + Hr.

The symmetric matrix H contains three independent phase curvature
parameters. Its spectral norm D is the largest change in the local
frequency vector per tile of travel, in cycles per tile. It does not
measure physical surface curvature. The sweep uses H = ±D ddᵀ with a
unit vector d chosen separately per wave. The signs are +, −, +.
The solver can fit a full symmetric H and receives no d, D, frequency
or mode count.

- **Stretch** aligns d with k. The ridges stay straight and their spacing
  changes.
- **Bend** makes d perpendicular to k. Ridge orientation changes across the
  image. For the primary transverse wave k = (u,0), the local vertical
  frequency becomes D rᵧ. Stretch leaves this coordinate zero.
- **Mixed** draws d uniformly in angle modulo π. Both spacing and orientation
  generally vary. The same random directions are reused across strengths.

Our known light projects along y. With slopes p and q along x and y,
the image is proportional to (1 + q)/√(1 + p² + q²). Near a flat sheet,
q has a first-order shading response and p has none. A bent ridge can
supply the missing directional signal. Other waves, interference and the
choice of local minimum also affect the results.

## Physical curvature control

We measured RMS principal curvature of the height graph independently
from H. For the first and second fundamental forms I and II, let
S = I⁻¹II. We report the per-tile square root of the spatial mean of
((tr S)² − 2 det S)/2, averaged across trials. Units are inverse pixels
at unit pitch. This quantity includes both the base wave and its chirp.

With D = 2 in the mixed family and σ = 0.02, we scaled all amplitudes
together on the same 15 surfaces. Increasing relief also strengthens
the image and depth signals relative to fixed sensor noise, so this
control does not isolate curvature as a causal variable.

| Amplitude scale | Mean RMS curvature | Image-only passes | First 15/15 | Automatic passes |
|---|---:|---:|---:|---:|
| 0.6 | 0.0870 | 0/15 | None through 20 | 12/15 |
| 1.0 | 0.1406 | 9/15 | 5 | 15/15 |
| 1.5 | 0.2001 | 15/15 | 0 | 15/15 |

The weakest surfaces still had three failures after 20 readings.
Two automatic stops were incorrect and one trial never met the stopping
threshold. High uncertainty within a selected model and a missing
component are distinct problems.

## Implementation

The [Zig kernel](../src/solver/waves.zig) exposes
`relief.reconstruction.waves.evaluateChirps`. Each mode is
`{a,b,u,v,Hxx,Hxy,Hyy}` in that order. The caller provides
(3 + 21K) × width × height doubles. The first three planes store height
and slopes. Remaining planes store derivatives in mode, parameter,
component, pixel order. Along a row the phase step advances by a
constant second difference. Two coupled rotations advance the phase
and the step, with direct resets every 128 columns. The stationary
four-parameter API shares the same implementation at compile time.

The [research estimator](../bench/reconstruction/chirp.py) starts flat.
For each of 17 coarse phase Hessians it removes the quadratic phase
from the image residual weighted by the two shading derivatives. The
matched filter includes the local change in the slope prefactor. A
zero-padded FFT ranks candidate central frequencies. We also try both
signs of the doubled horizontal phase when fitting the second wave.

A damped Gauss–Newton fit refines all seven parameters per wave. Each
extra wave must improve the noise-weighted residual sum of squares by
more than 7 log(1024). We retain two competing extensions after the
first wave, continue greedily up to six waves, and compare surviving
fits and near-transverse sign alternatives. This is a local search.
The [shared acquisition loop](../bench/reconstruction/continuous.py)
updates all surviving parameter vectors against image and depth data,
profiling out one unknown height offset. It queries the unused site
with the largest combined within-model and between-model predictive
variance.

A fixed budget scores the corresponding point on every trajectory
independently. Pass counts can fall as well as rise. The online decision
uses relative predicted variance ≤ 0.0025 on the image alone or on two
successive depth fits. Unresolved runs count as 20 readings when reporting
mean cost and do not count as successful stops. Only the scorer sees
true heights. We also report recovery on unmeasured pixels at the stop.

## Experimental protocol

Three waves have amplitudes 0.36, 0.19 and 0.11. Frequencies are drawn
within ±0.4 of (4,0), (1,3), (−6,1), with the first vertical coordinate
held at zero at the tile center. Phases and sensor noise are paired
across conditions. The [simulator](../bench/reconstruction/chirp_trials.py)
evaluates analytic slopes separately from the Zig kernel. Lighting is
calibrated at 90° azimuth and 45° tilt with albedo 0.6. Depth noise
σ = 0.005 and image σ are independent Gaussian standard deviations.
R² = 1 − Var(estimate − truth)/Var(truth) over the height tile. No sign
or scale alignment is allowed. A single measurement fixes only the
unknown constant offset.

The sweep uses trials 0–19, with smaller controls on matching prefixes.
Fresh trials 1000–1019 change phases, frequencies, directions and sensor
draws. Repeated strengths within a trial are paired. The tests establish
empirical budgets for this synthetic family. The solver does not handle
unknown albedo, occlusions, arbitrary phase fields or real camera noise
in this experiment.

## Reproduction

Run from the repository root on Linux with Zig 0.16 and NumPy. The report
reads the [main sweep](../bench/results/chirps.csv),
[direction controls](../bench/results/chirp-directions.csv) and
[scale controls](../bench/results/chirp-scale.csv). The trial runner
writes new copies to zig-out. The example builder replays trial zero
and the report checks each path against the archived scores and sites.

```sh
zig build test
zig build install-design -Doptimize=ReleaseFast
export OPENBLAS_NUM_THREADS=1
python3 -s bench/reconstruction/chirp_trials.py
python3 -s bench/reconstruction/verify_chirps.py
python3 -s bench/reconstruction/chirp_examples.py
python3 -s bench/reconstruction/chirp_report.py
```

Open `zig-out/chirps.html` offline. The acquisition traces continue past
the automatic stopping decision to measure every budget from zero to 20.
