# Dense reconstruction · G4 through G8

**Experimental on main.** The strongest transverse result required
independent depth samples. Under known lighting, the same exposure alone
failed the primary-wave test on all 200 phases. Unknown lighting still
permits exact sign twins. We have kept the G2 and G3 APIs and defaults.

![Transverse reconstruction and anchored height error](dense.png)

## Run it

Zig 0.16 or 0.17 is sufficient for the estimator. The [input](../examples/observation.json)
contains linear intensities and light calibration. It contains no reference
geometry. The [headless example](../examples/dense.zig) outputs JSON.
Generate the explorer from the [recorded trials](../bench/results/dense)
with the Python standard library. Open `zig-out/dense.html` offline.

```sh
zig build dense -Doptimize=ReleaseFast -- examples/observation.json result.json
python3 bench/reconstruction/report.py bench/results/dense
```

### Library contract

- Use `relief.reconstruction.dense`. Query `workspaceBytes(width * height)`
  with a checked site count, allocate that many bytes aligned to eight,
  and call `Solver.init(grid, storage)`. Use one workspace per concurrent
  solver. Supply a validated camera, domain and optional cuts. The workspace
  may be reused across frames of the same topology.
- `solve(input, options, start)` uses a packed row-major f64 image. The light
  points toward the source in camera coordinates. Optional reflectance
  replaces scalar albedo. Per-site standard deviations override sigma.
  Positive kernel taps sum to one, with offsets relative to the output
  pixel, clamped to the raster. A footprint crossing a cut is allowed.
  A footprint touching unmodeled radiance is discarded. Missing observations
  are separate from holes in the surface.
- All input slices must remain live and immutable through inspection of the
  result. Keep them disjoint from workspace. `heights()`, `residuals()`,
  `rows`, `labels` and `measured(i)` describe the last successful call.
  Residuals are prediction minus measurement, zero outside active rows.
  Component coverage means an anchor or potentially informative observation
  touches the component. It says nothing about individual frequency modes.
  Copy retained results before reusing the solver.
- Each unanchored component has zero mean. Unsupported or unobserved sites
  have zero output and false validity. Anchors carry independent precisions.
  Bad input or numerical errors invalidate scratch views. Discard partial
  comparison buffers on error. Returned reports preserve the last accepted
  finite state on a limit or stall. Inspect outer status, inner limits,
  applications, rejections and costs. Never infer uniqueness from convergence.
- `hypotheses.compare` records one report and packed field per supplied
  candidate in order. The CLI accepts an explicit start, a damped linear
  start, or flat by default. Under calibrated frontal orthography with
  no start or anchors it also tries opposite paraboloids of peak slope
  0.05. With `diagnostics` enabled, samples include unit normals and local
  radiance derivatives. The signed residual planes include the optics.
  The CLI supports rectangular grids. Use the library for cuts and holes.

## G4 · Dense nonlinear fit

The [solver](../src/solver/dense.zig) follows the
[variational specification](specification.md#5-reference-variational-problem).
It differentiates full clamped diffuse radiance, freezes pseudo-Huber
weights, and uses projected damped Gauss–Newton with PCG. Armijo backtracking
halves the step up to 20 times. A rejection raises damping without changing
the accepted field. Projection removes the unanchored DC modes. Blur uses
a separate gather and transpose scatter. Its positive preconditioner
uses a Jensen bound. The identity case uses the exact diagonal.

The synthetic observation is the continuous three-wave G2 surface sampled
on a 32 × 32 torus. All waves, phases and analytic slopes stay in the
scorer. Diffuse albedo is 0.6, tilt 45°, no added image noise. Fit with
the cubic derivative, sigma 1, delta 0.1, η = 0.001, λ = 0.00001, at most
24 outer and 96 inner iterations. The damped G2 start uses η = 0.009.
These are benchmark settings. Library defaults allow 100 and 200 steps.

| Azimuth | Original G2 R² | G3 hybrid R² | Dense R² | Primary gain | False amplitude | Normal MAE | Hits | Converged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0° | 98.35% | 95.96% | 99.69% | 1.004 | 0.00126 | 0.35° | 100/100 | 100/100 |
| 60° | −65.33% | 95.72% | 94.81% | 0.971 | 0.08998 | 1.54° | 100/100 | 100/100 |
| 90° | 19.53% | 21.42% | −53.82% | 0.371 | 0.09870 | 13.69° | 0/100 | 96/100 |

The first two columns give the [original 12-phase means](patches.md).
The remaining columns use [100 fresh phases per angle](../bench/results/dense/frozen.csv)
with seed 810231. All sites are supported. Scores include exhausted runs.
The primary has amplitude 0.36. Hits require gain within 20% and signed
phase within 15°. The false bin (−2, 1) is absent in truth. At 60°
the primary phase is about −2.18° while the false wave grows relative
to G3. The nonlinear method trades better primary amplitude for worse
whole-field accuracy at this angle.

[Paired start comparisons](../bench/results/dense/calibrated.csv) use G2
phases 0–12. G3 fields are available for phases 0 and 12 only. The scorer
asserts agreement of independently regenerated intensities and truth before
using the saved starts. At 60° on phase 0, flat, linear, consensus and
hybrid starts all reach about 94.8%. The linear start uses six accepted
steps against seven from flat. At 90° different starts converge to different
wrong shapes. There is no evidence here for promoting a default or adding
a pyramid. All objectives are evaluated on the native grid.

## G5 · Independent point depths

The [paired experiment](../bench/reconstruction/anchors.py) adds 64 depth
observations with Gaussian standard deviation 0.005. Both layouts use
identical noise per 4 × 4 cell. The unchanged seed is periodic nearest fill.
Geometry-only and photometric refinement start from that seed. Each actual
sample enters the anchor term once at precision 40,000. Image sigma 0.01,
delta 3 and η = 10 specify the fit. No low-resolution footprint is treated
as an independent point cloud. Footprint-averaged depth inputs are unsupported.

| 90° experiment | Mean height R² | Measured RMSE | Withheld RMSE | Hits | Converged |
|---|---:|---:|---:|---:|---:|
| Regular, phases 0–99 | 82.31% | 0.00488 | 0.08361 | 75 | 76 |
| Jittered, phases 0–99 | 99.52% | 0.00488 | 0.02145 | 100 | 100 |
| Regular, phases 100–199 | 83.65% | 0.00492 | 0.07971 | 77 | 79 |
| Jittered, phases 100–199 | 99.53% | 0.00493 | 0.02116 | 100 | 100 |

The [follow-up placement study](sampling.md) varies anchor count and
tests a separate two-start estimator for the transverse case.

The regular lattice samples only two opposite phases of the eight-pixel
primary along x. Moving each sample to a uniformly chosen pixel in its cell
breaks that alignment. The second block repeats an exploratory comparison
after seeing the grid failure. On those repeats the jittered geometry-only
interpolant had 0.2607 withheld RMSE. The image and anchors together supply
the improvement. This does not imply that random sampling always wins.

The [single-phase stress tests](../bench/results/dense/refinement.csv)
at 60° give 0.01546 withheld RMSE on the regular lattice, 0.01055 at
four times the density, 0.01861 around a hole and 0.02797 with tenfold
depth noise. A +0.08 depth bias leaves 0.07970 error. Printed texture
raises withheld RMSE to 0.07054. The signed projection magnitude of
height error on the print rises from 0.00021 to 0.01648. Absolute measured
and withheld errors preserve bias even when the separate R² column
centers the error.

## G6 · Conditional and blind inference

The [25-direction bank](../src/solver/hypotheses.zig) uses frontal and
three rings of eight lights. The blind CLI uses identity optics, unit
reflectance, no anchors, no supplied start, and a fixed input brightness
scale. It preserves reversal pairs. The preview minimizes total objective
with input-order tie breaking. Spread is the maximum componentwise slope
range among fits whose data cost is at most the winner's plus 10⁻⁷.
Conflicting signs above 10⁻⁶ in both directions flag ambiguity. The CLI
returns fields even when ambiguous. Abstain on a signed claim then.
A budget limit on any candidate makes the bank incomplete.

The [controlled study](../bench/reconstruction/uncalibrated.py) uses
16 × 16 tiles and six development plus six repeat phases. On the repeats,
known light and uniform paint score 99.88%. A 15° azimuth error gives
86.78%. A print scored −93.68% under constant paint and 99.87% under
the supplied material map. Combining light and paint errors gives
−89.09%. Luminance changes, clipping, cast shadows and a gloss lobe are
separate rows in [material.csv](../bench/results/dense/material.csv).

All 12 nonflat repeat cases in the blind run are sign-ambiguous. For the
uniform cases the selected previews average 99.87% against the chosen
orientation and −302.64% against the equally valid reversed twin. The
printed cases average −95.67% with a truth-selected candidate upper bound
of 44.05%. Accepting every preview therefore yields high orientation risk.
Abstaining on conflicts retains zero nonflat cases and six flat controls
with zero relief. Conditional error on retained nonflat cases is undefined.
All [900 candidate records](../bench/results/dense/candidates.csv) include
status and separate costs. Many fits hit budgets.

A separate orthogonal nuisance projection removes constant albedo, two
light tangents and a second shape mode from a whitened detail derivative.
Mean sensitivity falls from 338.36 to 233.60 on repeat phases. With an
independent scalar albedo at every lit pixel the residual vanishes to
roundoff. The scorer uses a thin SVD and the library supplies reorthogonalized
Gram–Schmidt for small column sets. Neither builds a dense projector.

## G7 · Pinhole and captures

[Normalized rays](../src/geometry/pinhole.zig) use pitch 1/f and the
height variable log(Z/Zref). The Jacobian includes the off-axis third
component. A constant shift multiplies distance. Convert small metric
anchor uncertainties with `geometry.perspective.logAnchor`. Tests cover
ray-plane and sphere normals, gauge, heterogeneous albedo and off-axis
derivatives. The [17 real crops](captures.md) use orthography and measured
directions. Their contrasting results preclude a general real-image claim.

## G8 · Cost and scope

Single-thread ReleaseFast on AMD Ryzen 5 5600X, Zig 0.16.0. One warm-up
and five measured trials. Milliseconds below are median / nearest-rank p95
(the maximum here). One hypothesis, one accepted outer step, three PCG
iterations, four operator applications. All sizes report iteration limit.
These are bounded pass costs. A converged solve can be much more expensive.

| Grid | Reference solver | Fused solver | Generate | Score | RGBA | File write |
|---|---:|---:|---:|---:|---:|---:|
| 256² | 116 / 126 | 75 / 79 | 1.03 / 1.16 | 1.08 / 1.17 | 0.08 / 0.12 | 0.04 / 0.05 |
| 1080p | 3796 / 3851 | 2519 / 2609 | 36 / 43 | 40 / 40 | 2.70 / 3.27 | 1.06 / 1.08 |
| 4K | 15599 / 15965 | 9837 / 10500 | 147 / 153 | 160 / 165 | 11.15 / 12.14 | 3.98 / 5.47 |

The timed path initializes the solver and workspace. File writes target
the OS cache. [Reference](../bench/results/dense/timing-reference.log)
and [fused](../bench/results/dense/timing-fast.log) logs include input hashes.
Fused identity optics combine Jacobian and transpose products. On a complete
torus KᵀK equals the squared anisotropic graph Laplacian. This reuses
radiance scratch. The reference uses explicit row scatters. A scalar
f64 gradient row needs two 8-byte loads. Its transpose needs two read/modify/
writes (32 bytes). First, second and mixed rows have logical gather plus
scatter volumes 48, 72 and 96 bytes before weights, indexing and cache
reuse. These are operand counts, not measured memory traffic.

On 64-bit hosts the solver reserves 154 bytes/site. Seven f64 work planes
hold accepted and trial states, two shading derivatives, weight, radiance
and residual. Seven more serve PCG. Labels, component storage and two
byte masks use 42 bytes/site. At 4K this totals 1,277,337,600 bytes before
inputs, visualization or retained hypotheses. The example stores every
field. Use sequential calls for memory-limited sweeps. No pixel-square
matrix, supersampled raster or inner-loop allocation is needed.

On 18 paired runs fused versus generic changed R² by at most 1.1 × 10⁻¹⁴.
Using f32 input and output storage with f64 arithmetic changed gain by
at most 6.46 × 10⁻⁸, phase by 0.000006°, normal MAE by 0.00000060°
and false amplitude by 4.09 × 10⁻⁸. Termination states agreed. No internal
precision reduction, parallel scatter, multigrid or blind mixed-precision
policy is promoted. No production throughput or universal bandwidth claim
has passed.

## Rebuild measurements

Use NumPy for synthetic scoring. The [capture instructions](captures.md)
list optional dependencies and archive locations. The reference data stay
outside the build. Run at the project root.

```sh
zig build test
zig build test -Doptimize=ReleaseSafe
zig build install-dense -Doptimize=ReleaseFast
zig build patches -Doptimize=ReleaseFast
python3 bench/reconstruction/dense.py
python3 bench/reconstruction/validation.py
python3 bench/reconstruction/anchors.py
python3 bench/reconstruction/uncalibrated.py
python3 bench/reconstruction/captures.py
python3 bench/reconstruction/diligent.py
python3 bench/reconstruction/verify_dense.py
python3 bench/reconstruction/report.py
zig build dense-bench -Doptimize=ReleaseFast -- --reference
zig build dense-bench -Doptimize=ReleaseFast
```

Append `--quick` after the argument separator for 256² only. The larger
factorial optical and noise resolution sweep and independent physical target
measurements remain outside this experiment.
