# Recoverability atlas

How much of a ripple survives one exposure? This first atlas measures a
restricted inverse problem where a clean answer is possible. Every test image
contains one sinusoidal height mode. The estimators know its direction, the
lighting and the uniform albedo. None receives its amplitude or phase.
One must also discover its frequency.

![Success map and signed profiles](atlas.png)

For overlapping waves, see [Atlas II · Crossed waves](crossed-waves.md).

## Read a slice

With seed 41, height 0.01 pixel pitches, Gaussian blur and read noise, and
light azimuth 85°, the sweep gave these counts out of 100 independent trials
per column. Each estimator sees the same exposures as the others.

| Period (px) | 3.01 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Known frequency, compensated, hits | 66 | 88 | 90 | 54 | 20 | 7 | 1 |
| Search, compensated, hits | 66 | 88 | 90 | 53 | 1 | 0 | 0 |
| Search, correct frequency | 99 | 100 | 100 | 96 | 41 | 5 | 0 |

At 3.01 px the search usually finds the right frequency but often gets
the geometry wrong. At 32 px the search itself becomes unreliable.
At 90° the signed problem is ambiguous for every period and amplitude.

A hit requires gain in [0.8, 1.2] and absolute wrapped phase error at most
15°. Phase tests registration as well as sign. A reversed profile is 180°
out of phase. The pass rule is at least 90 hits in 100 trials. For 90/100
the pointwise 95% Wilson interval is 82.6–94.5%. The sample does not establish
a true success probability above 90% or a significant difference from 88/100.
The plot connects sampled conditions for readability. There is no assumption
of monotonicity, interpolation of a threshold, or simultaneous confidence
guarantee across the grid.

## Where the band comes from

Let $x$ increase in pixel pitches, $z$ increase away from the camera and
$z(x)=A\cos(\omega x+\phi)$ with $\omega=2\pi m/256$. The exact forward
model before blur and integration is

$$
I=\rho\max\left(0,\frac{l_x z'-l_z}{\sqrt{1+(z')^2}}\right),
\quad l_x=\cos(\alpha)/\sqrt{2},\quad l_z=-1/\sqrt{2}.
$$

Here $\rho=0.6$ and $\alpha$ is azimuth measured from the direction of
height change. At $90^\circ$, changing the sign of $z$ leaves the entire
image invariant. Even noiseless data cannot decide between the two profiles.
The estimators abstain there. Abstentions are misses for signed recovery.

For small slopes, write $z=a\cos(\omega x)+b\sin(\omega x)$. If $C,S$
are the measured cosine and sine coefficients, normalized by $2/N$ over all
$N=256^2$ pixels, the compensated linear inverse is

$$
(\hat a,\hat b)=\frac{(-S,C)}{\rho l_x\omega H(\omega)},\qquad
H(\omega)=\frac{\sin(\omega/2)}{\omega/2}
\exp(-\sigma_b^2\omega^2/2).
$$

The uncorrected estimate sets $H=1$. Search first chooses the strongest
non-DC, non-Nyquist Fourier bin of the summed rows over all 127 candidates.
It then applies the compensated formula at that frequency. The forward
renderer uses nonlinear shading and numerical integration with 32 midpoint
samples per pixel and a normalized Gaussian truncated at four standard
deviations. The inverse uses the continuous optical response above.

Independent read noise with standard deviation $\sigma_r$ gives each
quadrature standard deviation $\sigma_r\sqrt{2/N}$ by orthogonality.
The small-slope signal relative to this noise is therefore

$$
R=\frac{A\rho |l_x|\omega H(\omega)}{\sigma_r\sqrt{2/N}}.
$$

At fixed height the derivative costs signal at long periods. At short
periods the optics suppress contrast. Dividing by the transfer function
also amplifies noise. The atlas reports $R$ for the noisy sensor as a
diagnostic at the true frequency. It omits search errors, nonlinear
harmonics and aliasing. Averaging 256 repeated rows is a substantial
advantage unavailable for most local details in photographs.

## A second explanation for every image

A flat sheet with spatially varying albedo $I(x)/(-l_z)$ has identical
radiance. The renderer checks feasibility and equality before sampling and
shares the resulting exposure across both interpretations. False height RMS
scores the estimate against this flat truth. A perfect recovery of the
sinusoid invents $A/\sqrt{2}$ RMS height on the sheet. The ambiguity is
physical. Constant albedo is an assumption the image alone cannot verify.

## Reproduce and inspect

Run from the project root with Zig 0.16 or 0.17. Each invocation prints a new
directory under `zig-out/reconstruction`. Open `report.html` locally.

```sh
zig build test
zig build synthetic -Doptimize=ReleaseFast -- --suite smoke --method controls
zig build synthetic -Doptimize=ReleaseFast -- --suite development --seed 41
zig build synthetic -Doptimize=ReleaseFast -- --suite resolution --seed 41
zig build synthetic -Doptimize=ReleaseFast -- --suite atlas --seed 41
zig build synthetic -Doptimize=ReleaseFast -- --replay path/to/trial.json
```

- Smoke reproduces 15 legacy cases with a centered binomial filter.
- Development uses eight trials per cell on a separate random stream.
- Resolution covers seven cycle counts (85, 64, 32, 16, 8, 4, 2), two
  amplitudes (0.01, 0.05), three azimuths (0°, 75°, 90°) and two sensors.
  Both integrate pixel footprints. The noisy sensor adds 0.8 px Gaussian
  blur before integration and read noise of standard deviation 0.005 after it.
- Atlas adds 30°, 60°, 85° and 89° while retaining the same 8,400 resolution
  trials. Its 196 cells contain 19,600 exposures and 58,800 estimator results.
  Random phase and noise are keyed by seed, split, condition and trial.

The manifest records build settings, source fingerprint, method order and
grid. The CSV reports each cell and method. Gain includes wrong frequencies
as zero up to roundoff. Mean absolute phase excludes undefined phases, so
read it alongside phase_count. The raw JSONL stores per-trial coefficients,
hashes, error metrics, coverage and elapsed time. A profile is scored on
256 columns once, irrespective of how many rows the sensor observes.

Use **Save trial for replay** to export any exposure. Replay checks the Zig
source fingerprint and reruns all three methods. Trial numbers in the UI
start at one and request indices start at zero. The runner also saves the
first trial and the first hit and miss when present for the compensated
known-frequency estimator. Compare numerical results on the same build and
platform. Timings naturally vary.

## Scope of G0

The [benchmark code](../bench/reconstruction) is separate from the public
colorization API. Analytic surfaces beyond waves have unit tests. This
sweep covers only periodic, horizontally varying waves under a single
directional light. The [broader plan](synthetic-benchmark.md) includes
further controls and surfaces. General 2D recovery, unknown materials,
unknown lighting and photographic validation remain open.
