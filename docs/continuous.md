# Continuous-frequency geometric discovery

A Fourier bin is one cycle across the observed window. The new estimator
can fit any real spatial frequency inside the sampling band. It starts
flat, discovers waves from one calibrated exposure and jointly updates
amplitudes, phases and both frequency coordinates after each depth query.

![Half-bin reconstruction and recovery by depth budget](continuous.png)

## Measured depth budgets

For half-bin and randomly displaced waves, these are the smallest
fixed budgets with 30/30 passes per family in the development sweep.
The automatic rule sees no truth and typically takes more measurements.

| Image σ | Half bin | Random offsets | Mean automatic cost, half bin | Mean automatic cost, random |
|---|---:|---:|---:|---:|
| 0.005 | 0 | 0 | 0 | 0 |
| 0.010 | 0 | 0 | 0.80 | 0 |
| 0.020 | 4 | 4 | 6.57 | 6.47 |
| 0.030 | 7 | 7 | 9.33 | 9.37 |

At σ = 0.03 only 10/30 half-bin trials passed from the image alone.
Six adaptive probes passed 26/30 and seven passed 30/30. Random point
placement needed 12 for its first 30/30 on the same tiles. In the
random-frequency family both point selectors first passed 30/30 at
seven. The restricted integer solver failed every tested half-bin and
random trial at both noise levels through 16 depths (15 per condition).

**Fresh trials at σ = 0.03.** Indices 1000–1029 were reserved for
validation. Seven adaptive readings passed 30/30 random-offset and
29/30 half-bin cases. The remaining half-bin failure (1004) persisted
through 16 measurements with the default search. Its estimated
frequencies were wrong despite low predicted uncertainty.

We then reran all 30 fresh half-bin cases retaining six alternatives
at the branching step instead of three. Seven readings passed 28/30
and **eight passed 30/30** (0.78125% coverage). Automatic stopping
used 9.6 readings on average and at most 11. All 30 passed both on
the full tile and on unmeasured pixels. Mean whole-tile R² was 99.804%
and the worst was 99.175%. This wider search was examined after a
failure, so the result is exploratory. Its acquisition paths differ
from the default. The two searches need not improve in lockstep.

The tilted development control at σ = 0.03 passed 29/30 with default
stopping and 30/30 with the wider search. The full 150-trial σ = 0.005
development sweep passed from the image alone. The solver does not
know the true component count. Matching the count by itself does not
establish that it found the right surface.

## Why more depth alone cannot fix an integer dictionary

For each ground-truth height tile we removed the mean, computed a 2D
DFT and grouped conjugate bins into real waves. By orthogonality, the
best k-wave integer approximation retains the k largest group energies.
This analytic upper bound even permits all grid frequencies, including
Nyquist. The oracle sees true heights only during scoring.

| Wavevector displacement | Mean maximum R² with eight integer waves | Median integer waves for 99% |
|---|---:|---:|
| On grid | 100% | 3 |
| Quarter bin | 91.18% | 57.5 |
| Half bin | 81.45% | 108 |
| Uniform offsets | 92.49% | 48 |
| Uniform including primary tilt | 83.71% | 107.5 |

These are 30-tile summaries. The median averages the two middle counts.
Fractional frequencies spread energy over a grid of integer frequencies
when a finite observation window cuts through a cycle. A single
continuous wave still needs only four real parameters.

## Estimator

The [Zig kernel](../src/solver/waves.zig) takes caller-owned storage
and modes (a,b,u,v). Coordinates X,Y are centered pixel positions
multiplied by 2π/width and 2π/height. With θ = uX + vY,

    z = a cos θ + b sin θ
    t = −a sin θ + b cos θ
    p = (2πu/width) t
    q = (2πv/height) t
    ∂z/∂u = Xt,    ∂z/∂v = Yt.

Slope derivatives include the derivative of the frequency prefactor.
We advance sine and cosine by rotation along each row, resetting every
128 columns. The output has 3 + 12K packed planes for K waves, including
the height and slope Jacobians. No periodic wrapping is used.

The [NumPy search](../bench/reconstruction/continuous.py) drives this
kernel and the Zig depth selector through the benchmark bridge. It uses
a fourfold zero-padded FFT of the residual times the two shading
derivatives. The FFT seeds a continuous least-squares optimization. A
second harmonic supplies signed candidates for weak transverse slopes.
Two peaks in similar frequency rows can be the sum and difference of a
pair of waves. Their half sum and half difference offer another joint
start when a harmonic is obscured by interference.

A damped Gauss–Newton fit minimizes noise-weighted image and depth
squared errors. Subtracting the mean depth residual profiles out a
free datum. Each mode costs 4 log(1024) in the selection criterion, with
a cap of eight modes. After the first wave the default search explores
three alternatives, then extends each greedily. Keep finalists within
80 penalized cost units of the best and try reversing each nearly
transverse wave separately. Update all survivors at every acquisition.
Weights are proportional to exp(−cost/2). They approximate relative
plausibility and can double-count nearby minima.

The depth design uses between-fit disagreement and within-fit covariance.
Noninteger waves are generally nonorthogonal. For height Jacobian D
(pixels by parameters), local covariance C and mean-removal matrix H,
the predicted shape variance is tr(HDCDᵀH)/1024. We compute it using
centered Jacobian columns. Point predictions instead subtract the mean
Jacobian over measured sites to account for the unknown datum. The
automatic rule accepts image-only risk ≤ 0.0025 or two consecutive
low-risk depth fits. Risk divides predicted error variance by itself
plus estimated height variance. It is conditional on the retained models.

## Protocol and limits

The [independent renderer](../bench/reconstruction/continuous_trials.py)
uses three cosines on a finite 32 × 32 tile with amplitudes 0.36,
0.19 and 0.11 and base frequencies (4,0), (1,3), (−6,1). The solver
receives none of those values. For quarter- and half-bin trials every
coordinate except the primary vertical frequency is independently
shifted by ±0.25 or ±0.5. Random shifts are uniform on [−0.5,0.5].
The tilted control shifts all six coordinates. Even in the transverse
cases the estimator freely fits both coordinates.

Lighting is calibrated at 90° azimuth and 45° tilt, albedo 0.6.
Image σ is known. Depth noise σ = 0.005. All noise is additive Gaussian.
A pass means 1 − Var(estimate − truth)/Var(truth) ≥ 0.99. Only the
constant offset is ignored. We also score pixels never probed by the
time of the decision. The one-reading case cannot establish a shape
contrast because of the free datum.

The grid control restricts the proposal FFT to integer bins, disables
paired sideband proposals and branching, and fits coefficients only.
The exact integer projection above isolates the representation limit
independently of those search differences. Results concern sparse
sinusoidal surfaces, not unconstrained photographs or a universal
sample minimum.

## Reproduction

From the repository root on Linux with Zig 0.16, NumPy and Matplotlib,
the report and verification scripts use [paired paths](../bench/results/continuous.csv)
and the [wider search control](../bench/results/continuous-wide.csv).
The trial runner regenerates both under zig-out. The verification checks
analytic slopes and shading, central differences, measured offsets,
site uniqueness and live early exits against archived traces.

```sh
zig build test
zig build install-design -Doptimize=ReleaseFast
export OPENBLAS_NUM_THREADS=1
python3 -s bench/reconstruction/continuous_trials.py
python3 -s bench/reconstruction/verify_continuous.py
MPLBACKEND=Agg python3 -s bench/reconstruction/continuous_report.py
```
