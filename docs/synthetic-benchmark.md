# Synthetic ground-truth benchmark suite

**Status** — G0 is underway. The [recoverability atlas](recoverability-atlas.md)
implements the periodic single-mode sweep, controls, scoring and replay.
The [2D extension](crossed-waves.md) measures paired wave mixtures.
The broader suite and general reconstruction API remain planned.
The following roadmap includes both current and future work.

## 1. First question and first result

Given one exposure, how small a **signed height variation** survives as a
function of wavelength, orientation, lighting, optical blur, noise and what
we know about the material? Answer with curves for individual conditions.
A 4K output dimension says nothing about the finest recovered wavelength.

The first report should show a real ridge, a painted plane producing the
same pixels and the reconstruction returned for both. Alongside them show
signed profiles on common axes, normal errors, missing estimates and the
input information each method received. Then show gain and phase against
wavelength. A method can fit the pixels perfectly and fail this test.

Build the scorer before a solver. Run it first against answers whose errors
are known by construction. The suite is useful as soon as it can detect an
inverted relief, a phase shift, lost amplitude and spurious relief on paint.

## 2. Isolation and reproducibility

Use three separate Zig modules plus a small executable under
`bench/reconstruction/`. Register them explicitly in `build.zig`. The
existing package manifest includes `bench/`. Keep the color performance
command and the current experiment intact.

| Module | Reads | Produces | Must never import |
|---|---|---|---|
| `reference` | Case parameters and random streams | Analytic truth and simulated exposure | Solver, solver stencils or inverse camera code |
| `relief` | Public observations, declared calibration, settings and workspace | Estimates and diagnostics | Benchmark modules |
| `score` | Truth and a completed estimate | Trial metrics, flags and profiles | Solver internals |
| `runner` | Versioned manifests and selected methods | Restricted inputs, reports and replay records | No estimation logic belongs here |

Share simple data types and coordinate conventions. Implement reference
derivatives, projection and image formation independently. A test that
renders with the same finite differences later inverted can conceal a sign,
phase or boundary error in both implementations.

Separate the following records in memory. Do not pass the estimator a
pointer to a case containing truth or a callback that can reach it.

- **Case** holds dimensions, pitch, analytic parameters, camera, material,
  light, optical settings, noise law, exposure, split, pair ID and trial seed.
- **Truth** holds center depth, analytic unit normals, component IDs, support,
  crease locations, material and optical coverage. Keep individual fields
  optional for baselines that need only a subset.
- **Observation** contains a linear intensity plane, public masks and only
  the metadata allowed by the track. A track with a supplied silhouette,
  cut graph, light probe or albedo map must name that information.
- **Estimate** contains the depth variable, normals, status, component labels,
  validity, abstentions and any competing hypotheses. Keep measured values
  separate from filled pixels. Reject nonfinite valid estimates.
- **Trial** joins immutable inputs, method version, settings, termination,
  coverage, metrics and run costs. Truth-derived scores never feed back
  into the choice of hypothesis, start, sign or regularization.

Use independent deterministic streams for surface variation, phase, shot
noise, read noise and initialization. Derive keys from a versioned sequence
of integers including case, trial, stream and pixel index. Use a specified
integer mixer, fixed byte order and documented integer-to-uniform conversion.
Pin test vectors before relying on the stream. Pairing deliberately shares
the appropriate noise stream. Adding a case, changing worker count or
skipping a masked pixel must leave every other realization unchanged.

Store schema version, source revision, Zig version, target, optimization,
precision, stream version, parameters and hashes of the truth and observation.
Require byte-identical replay on the same build and target. Across math
libraries or targets compare floating results with declared tolerances.
Stream one trial at a time. Save full arrays only for named examples and
failures selected by a deterministic rule.

## 3. Geometry and scene construction

Use zero-based integer pixel centers, x right, y down and Z away. In the
initial orthographic fixture set $x=i h_x$, $y=j h_y$, with unit pitch
unless declared otherwise. Use centered offsets $X,Y$ for polynomial and
radial shapes. Return $z,z_x,z_y$ analytically in double precision. The
camera-facing normal is

$$
n=(z_x,z_y,-1)/\sqrt{1+z_x^2+z_y^2}.
$$

For a unit direction $e$ in the image plane write $u=e_x X+e_y Y$.
For periodic modes use $\theta=2\pi(mi/W+nj/H)+\phi$ and
$k=2\pi(m/(W h_x),n/(H h_y))$. A positive depth peak points away from
the camera. A raised ridge toward it has negative height relative to its base.

| Order | Surface or control | Definition and independent check |
|---|---|---|
| 1 | Plane | $z=c+pX+qY$. Known constant normal. Test offset changes and unequal pitches. |
| 1 | Oriented sinusoid | $z=c+A\cos\theta$, gradient $-Ak\sin\theta$. Check period, sign and derivative scale. |
| 1 | Painted twin | Flat geometry with analytically matched radiance. See section 5. |
| 2 | Quadratic patch | $z=c+pX+qY+(aX^2+2bXY+dY^2)/2$. Include saddle, bowl, cylinder-like and planar Hessians. |
| 2 | Spherical cap | $z=c-\sqrt{R^2-X^2-Y^2}$. Derive normals independently from the radius vector. Mask grazing samples. |
| 2 | Cylinder | Replace the radial square by $u^2$. Rotate and compare the invariant axial direction. |
| 2 | Gaussian ridge | $z=c-A\exp(-u^2/(2s^2))$. Vary width and sign. Compare center, peak and half-height width. |
| 2 | Crease | $z=c+a\lvert u\rvert$. Depth is continuous. Mark the normal undefined exactly at the crease. |
| 3 | Step and occlusion | Use two planes with known ownership and explicit graph cuts. Include a hole, T junction and disconnected islands. |
| 3 | Chirp | Phase $2\pi(f_0u+bu^2/2)+\phi$. Keep the local frequency below Nyquist for the main track. |
| 3 | Composite | Superimpose known small modes on a curved base, then vary independent albedo. Test leakage and lost detail. |
| 4 | Perspective | Intersect calibrated rays with a plane or sphere. Choose the nearest positive intersection. Derive normals in camera space. |

Include axis-aligned and oblique cases. A useful non-axis check on a
256² grid uses $(m,n)=(24,18)$, with a 30-cycle radial magnitude. Compare
against $(30,0)$ at the same light angle relative to the wave vector.
Use distinct tests for fixed amplitude and fixed peak slope $A\|k\|$.
They ask different questions about bandwidth.

At a visibility boundary, retain the center hit and the pixel's fractional
coverage separately. Average radiance over subpixels. Never average the
depth of two sheets into a fictitious intermediate surface. Report smooth
interior, mixed footprint and boundary results separately.

## 4. Independent exposure simulator

### Exact regression mode

Mirror the published [fixture parameters](evaluation.md#a-reproducible-one-dimensional-slice)
without copying its reconstruction code. Use a 256 × 8 grid with identical
rows, periodic x, zero phase, $A=0.05$, albedo 0.6, no ambient, unit
source power and light tilt 45°. The azimuth is measured from the direction
of height change. Construct the perpendicular case with an exact zero
projection. Evaluate the continuous gradient at centers. Apply the five-tap
binomial filter along x and omit all other filtering and noise.

Compare a **single row** to the original 256-sample calculation. Use
periods 4, 8, 16, 32, 64 and azimuths 0°, 75°, 90°. Compare the full
15-case grid to independent identities and the rounded examples below.
The predicted noise SD assumes 0.005 after filtering. It is an analytic
quantity even in this noiseless run.

| Case | Expected result |
|---|---|
| Period 8, azimuth 0° | Mean amplitude 0.049971 and SD 0.001820, within 0.000001 of the rounded values |
| Period 8, azimuth 75° | Same noiseless estimate, SD 0.007034 within 0.000001 |
| All perpendicular cases | Fundamental magnitude below $10^{-12}$ and signed amplitude unavailable |
| Every periodic row | Filter gain $\cos^4(\pi/T)$ for period $T$, absolute coefficient error below $10^{-12}$ |

This mode checks the benchmark against known mathematics. Only its
diagnostic projection is allowed to know the frequency and phase in advance.

### General sensor mode

1. Evaluate continuous geometry and material on a regular subpixel grid.
   For subdivision $s$, offsets are $(r+0.5)/s-0.5$ per axis. Start at
   $s=4$. Compare against 8 and 16 on representative high-frequency cases.
2. Compute outgoing intensity $I=\rho[b+E\max(0,n\cdot\ell)]$ with
   $\ell=(l_x,l_y,-l_z)$. For initially lit cases verify the dot product
   remains positive. Flag attached shadows. Later inject cast shadows and
   specular contamination as separate model-violation cases.
3. Blur **radiance** on the fine grid with a normalized separable Gaussian
   specified in native pixel units. Truncate at four standard deviations.
   Zero blur means identity. Extend periodic fixtures by wrap and analytic
   fixtures by evaluating their halo. Exclude unsupported footprints.
4. Average the subpixels in each detector cell exactly once. Start with
   ideal linear intensities. Then add independent Gaussian read noise.
   Extend with Poisson photoelectrons at a declared conversion gain,
   read noise in electron units, exposure scaling, saturation and rounding
   to declared bit depth. Preserve the unclipped expectation for diagnostics.
5. Record observed invalidity separately from missing surface support.
   Supply a scalar noise scale or an explicitly allowed noise model.
   Per-pixel variances computed from unobserved truth can leak shape.
6. Cast observations to the tested input precision only after capture.
   Keep a double-precision reference path. Validate constant preservation,
   kernel normalization, an impulse, noise moments and quantizer endpoints.

On smooth cases compare the change in the fitted fundamental between successive
subdivisions. Target less than 0.1% of the unblurred reference amplitude
when observable. Near a null use an absolute intensity tolerance of $10^{-6}$.
If the check fails, refine or flag the fixture as unconverged. Use separate
coverage convergence tests at silhouettes. These are proposed checks on
the simulator, independent of the reconstruction thresholds.

## 5. Negative controls and input tracks

Construct a true corrugation and a flat painted sheet. At each continuous
sample set the flat albedo to

$$
\rho_{flat}(x,y)=I_{wavy}(x,y)/(b+E l_z).
$$

Require a positive denominator and reflectance in [0,1]. Reject infeasible
fixtures instead of clipping the albedo. Verify pre-optics equality within
$10^{-12}$. Feed the same verified radiance realization through the same
sensor and reuse the resulting bytes for the two blind observations.
A second pair uses opposite height signs under frontal lighting. Include
an oblique case with both lateral light and height reversed in the blind track.

| Track | Supplied to estimator | Appropriate interpretation |
|---|---|---|
| Diagnostic | One known mode and full calibration | Check estimator algebra and predicted variance only |
| Calibrated | One exposure, known camera, material, light and declared mask | Conditional shape recovery |
| Partial | Same exposure with one prior removed or perturbed | Sensitivity to a particular assumption |
| Blind | One exposure, documented defaults and any explicitly named mask | Hypotheses, abstention and sign ambiguity |
| Refinement | Exposure plus independent depth and its uncertainty | Improvement over the unchanged seed |

With identical public inputs and estimator seed, blind outputs must agree
for both twins. Compare the resulting prediction to **both** truths.
An unqualified unique-shape claim fails the ambiguity check. A deterministic
conditional guess can still be useful if its assumptions are reported.
Known per-pixel albedo makes the calibrated twins distinguishable.
Report paired trials as one statistical unit. Test printed letters,
grayscale stripes and checkerboards separately from the exact twins.

## 6. Score definitions and scorer tests

Use a fixed evaluation domain chosen before solving. Record eligible, estimated,
abstained, invalid and failed counts. Never remove a difficult case because
a method failed. For conditional per-pixel errors show coverage alongside
the number. Count missing trials as misses in the resolution rule.

**Gauge.** Use the reference graph after the declared cuts. On an unanchored
orthographic component remove the weighted mean of estimate minus truth.
For perspective remove that mean in log depth. Anchored components receive
no alignment. Keep the same offset for every band. Do not fit tilt, reflect
sign, rescale amplitudes or let a method create extra gauges by splitting
the output. For islands without relative anchors, a depth jump magnitude
is unobservable. Score edge placement and leakage separately.

**Periodic transfer.** Compute only the requested complex modes in the first
version. For complete periodic support,

$$
C_k(z)=\frac{2}{N}\sum_{i,j}z_{ij}\exp[-2\pi\mathrm{i}(mi/W+nj/H)],
\qquad T_k=C_k(\widehat z)/C_k(z).
$$

For a single non-DC, non-Nyquist cosine, $C_k=A\exp(\mathrm{i}\phi)$.
Test sign with the wrapped argument of $T_k$. Use a joint least-squares
fit of constant, cosine and sine on a prescribed irregular reference mask
when the design has full rank. Record rank failure. A missing estimate
on required periodic support is a miss. A separate partial-support score
may describe what was recovered. Report mean-square energy outside the
fitted constant and target mode to reveal invented detail.

**Spatial scores.** Report RMS depth and slope error, median and 90th percentile
normal angle using atan2 of cross magnitude and dot, and the
[octave scores](evaluation.md#validation-plan-for-a-future-estimator).
For ridges measure signed displacement, amplitude and width. At a cut report
error on each side in 1, 2, 4 and 8 pixel strips. Perturb one component and
measure the induced change in the other under identity optics. Optical mixing
needs its own test. For a flat truth use absolute false RMS height and slope.

| Injected answer | Scorer must report |
|---|---|
| Truth plus constant | Zero aligned error for free offset. Known offset error with anchors. |
| Twice the amplitude | Gain 2, phase 0, resolution failure |
| Inverted sign | Gain 1, absolute phase 180°, resolution failure |
| Shift by one sample at period 8 | Absolute phase 45° |
| Flat answer on corrugation | Gain 0, undefined phase, miss, even when normal error is small |
| Corrugation on a flat sheet | False RMS height $A/\sqrt{2}$ over whole periods, no gain ratio |
| Truth plus orthogonal mode of amplitude B | Unchanged target coefficient and residual energy $B^2/2$ |
| Opposite unit normals | 180°, without an absolute dot product |
| All abstentions or failed solve | Zero coverage and zero successful trials, no fabricated mean error |

Use $10^{-10}$ absolute error for dimensionless analytic double-precision
checks on unit-scale fixtures, with explicit near-zero handling. Treat
undefined values as null plus a reason. No NaN tokens in JSON.

## 7. Workloads and reporting

| Preset | Contents | Trigger |
|---|---|---|
| `smoke` | The 15 regression cells, analytic scorer tests, painted and sign twins, masks and an oblique case | Every test run |
| `development` | Small signed surface library and phase/noise sweeps with public tuning seeds | After a numerical change |
| `resolution` | Frozen factorial grid below on independent evaluation seeds | Explicit release or research run |
| `stress` | Extreme slopes, aliasing, exposure mismatch, gloss, masks and 1080p/4K memory tests | Explicit diagnostic run |

First resolution grid per method and input track, 256² unit-pitch samples,
uniform albedo 0.6, zero ambient, unit intensity, 45° tilt, x-directed
corrugations and independent uniform phases over a full turn.

| Axis | Values |
|---|---|
| Horizontal cycle count | 2, 4, 8, 16, 32, 64, 85 |
| Peak height in pitch units | 0.01, 0.05 |
| Relative illumination azimuth | 0°, 75°, 90° |
| Sensor | Pixel integration only, or integration with Gaussian blur SD 0.8 px and read noise SD 0.005 |
| Trials per cell | 100 paired phase and noise seeds across methods |

This gives 84 cells and 8,400 trials per method per track. Report the
actual period $256/m$, including 3.012 pixels for 85 cycles. Run the
oblique and fixed-slope sweeps separately. Reserve a distinct seed family
and different surface combinations for held-out results. Freeze method
settings and a manifest digest before scoring. Changing them starts a new
evaluation with a fresh held-out split.

Use a fixed nominal positive noise scale for a noiseless solver input.
Record it as a weighting parameter, distinct from simulated noise. For
perpendicular illumination pair phases separated by half a turn in an
additional symmetry check. Keep the main 100 trials independent. Flipping
the signed profile leaves perpendicular-light radiance unchanged. A blind
method that appears to distinguish those paired inputs warrants a leakage
audit before any performance claim.

Apply the [proposed resolution rule](evaluation.md#validation-plan-for-a-future-estimator).
A success requires gain in [0.8,1.2] and absolute wrapped phase at most 15°.
A cell passes at 90 or more successes out of 100. Show the 95% Wilson
interval, raw numerator and denominator, false relief and failure counts.
A passing observed proportion does not establish a 90% population lower bound.
Keep disjoint passing bands and unexpected null-direction successes visible.
Never infer a universal cutoff from these tests.

## 8. Proposed commands and artifacts

```sh
zig build test
zig build synthetic -- --suite smoke --method controls
zig build synthetic -- --suite development --method directional --seed 41
zig build synthetic -- --suite resolution --method dense --track calibrated
zig build synthetic -- --replay zig-out/reconstruction/run/trial.json
```

The first change adds the smoke target. Add each method or suite flag only
when supported. Unknown combinations fail clearly. A replay record embeds
the complete small case definition or a pinned manifest reference and
digest, method configuration and all stream keys. Write into a unique
run directory. No network access or external datasets are required.

- `manifest.json` records versions, settings, cases, seed derivation and units.
- `trials.jsonl` contains one row per trial with input hashes, status, scores,
  stage timings and peak allocated bytes. Keep timing out of equality checks.
- `summary.csv` groups by method, track and full condition. Emit null reasons,
  counts, intervals and errors. Verify group totals against the manifest.
- `trial.json` is the selected replay case. Retain the first failure by case
  order plus a representative passing example when available.
- `report.html` is a self-contained local report. Show the observation, truth,
  recovered depth, signed error, normal error and validity, with linked
  profiles and frequency plots. Use fixed shared depth bounds and a separate
  symmetric error scale. Exclude all visualization from numerical scoring.

**First milestone exit.** A clean build can run smoke without an estimator,
reproduce the old coefficient results, catch every injected failure, verify
identical twin inputs and replay a case. Make the first scientific claim
only after a non-oracle method runs the declared evaluation track.
