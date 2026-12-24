# G2 · Recovery from normals and intensities

The first two solvers share one projected least-squares implementation.
A normal supplies two slope constraints. A calibrated diffuse intensity
supplies one directional constraint at a lit reference plane. How much
of a given surface each one preserves depends on the light, surface slopes,
sampling and discretization.

![Comparison on the three-wave tile with transverse light](recovery.png)

## First measurement

These results use the three frequencies and amplitudes of the G1 example
on a periodic 32 × 32 grid, without the cut and the hole. The independent
renderer samples continuous normals and full nonlinear shading at the
same sites. No noise, blur, quantization, learned prior, height anchors
or supplied wave vectors enter either inverse. Light tilt is 45° from
the viewing direction. The intensity solver knows the light and assumes
uniform diffuse albedo 0.6. The normal solver needs neither.

Mean explained height variance over 12 phase draws, using cubic derivatives
for both inverses, is shown below. R² = 1 − SSE / SST, after subtracting
only the allowed constant. A negative score means a flat estimate has
smaller squared error. We never fit a scale, phase shift or sign to the answer.

| Light azimuth | Analytic normals | Intensity | Intensity primary hits |
|---|---:|---:|---:|
| 0° | 99.78% | 98.35% | 12/12 |
| 30° | 99.78% | 96.53% | 12/12 |
| 60° | 99.78% | −65.33% | 12/12 |
| 85° | 99.78% | 71.30% | 12/12 |
| 90° | 99.78% | 19.53% | 0/12 |
| Frontal | 99.78% | Abstained | — |

At 60° the original (4,0) component passes its amplitude and phase test,
but the reconstructed field is dominated by a false wave. In the first
trial the (−2,1) component has amplitude 0 in truth, 0.00694 in intensity
and 0.53957 in reconstructed height. The true primary has amplitude 0.36.
The false frequency is the sum of (4,0) and (−6,1). Nonlinear diffuse
shading generates this interaction near a weak direction of the linear
inverse. The shallow mixture at 60° scores 95.75%. This contrast illustrates
why the full-field score matters alongside a target-frequency test.

At 90° the primary lies in the directional null. Two other components
remain visible. With frontal light the entire first derivative vanishes
and the solver reports `no_information`. A converged solve alone cannot
detect a missing spatial frequency. In particular, the eight-pixel single
wave at 90° converges to flat with zero explained variance.

### Discrete round trip and continuous sampling

Generating normals with G1 and integrating with the same forward differences
gives a maximum height RMSE below 6 × 10⁻¹⁴ on these periodic fixtures. This
checks the algebra. It does not measure recovery from independent samples.

For a wave with angular frequency θ per pixel, the forward difference
has symbol (exp(iθ) − 1) / h. Its phase differs from an analytic derivative
by θ/2. At an eight-pixel period the recovered primary therefore lags by
22.5°, exceeding the 15° hit tolerance. We tested a four-sample cubic
derivative using offsets (−1,0,1,2) and coefficients (−2,−3,6,−1)/(6h)
with the same regularization. The cubic option assumes a complete periodic
grid. It has no extra checkerboard null.

| Period in pixels | Forward normals R² | Cubic normals R² |
|---|---:|---:|
| 16 | 96.13% | 100.00% rounded |
| 8 | 84.31% | 99.85% |
| 4 | 33.71% | 91.13% |
| 2⅔ | −65.01% | −14.87% |

The flat painted twin of the eight-pixel wave gives the same intensity
as the geometric wave. At 0° the cubic intensity inverse introduces
0.03571 RMS height on paint. Measured flat normals and the flat baseline
return zero. The constant-albedo assumption is consequential even with
perfectly known lighting.

### G1 with a cut and a hole

The [open-grid example](../examples/recover_cut.zig) uses the G1 scene
at 64 × 64 with pitch 0.5, a curved cut and 4,001 valid normals. The
cut and support mask are given to both solvers. We remove the mean of
each connected sheet independently. Neither measurement determines the
1.2-unit step between sheets. Recovering that offset requires additional
information such as a height anchor on each sheet.

| Measurement | Within-sheet R² | PCG iterations |
|---|---:|---:|
| G1 discrete normals | 100% rounded | 389 |
| Analytic normals | 96.30% | 391 |
| Intensity at 0° | 62.73% | 4,917 |
| Intensity at 90° | −37.77% | 3,752 |

This is one fixed phase with forward differences and open boundaries.
All four solves reached a relative residual below 10⁻¹⁰. The discrete
round trip had relative height error 1.88 × 10⁻¹⁰. The image solves
required a larger iteration budget than the default 2,048. For a
controlled comparison of stencil choice alone, use the periodic grid.

## Public interface

Use Zig 0.16 or 0.17 and the `relief` build module. Input planes follow the
[G1 view contract](geometry.md). The output and anchor arrays are packed
in raster order. Scratch and output must be mutually disjoint and must
not overlap any input, including masks. Inputs may alias each other.
Allocate workspace once and reuse it between calls. The leading storage
estimate is 112 bytes per raster site on 64-bit targets, including worst-case
component storage. Use the checked query for the exact reservation.

```zig
const std = @import("std");
const relief = @import("relief");
const g = relief.geometry;
const r = relief.reconstruction;

pub fn integrate(allocator: std.mem.Allocator, cam: g.Camera, dom: g.Domain,
    measurements: r.MeasuredNormals, heights: []f64) !r.Summary
{
    const req = try r.workspaceRequirements(dom.width, dom.height);
    const storage = try allocator.alloc(f64, req.bytes / @sizeOf(f64));
    defer allocator.free(storage);
    return r.integrateInto(cam, dom, measurements, .{}, heights,
        std.mem.sliceAsBytes(storage));
}
```

- `r.integrateInto` (also `g.integrateInto`) consumes x, y, z normal
  planes and optional byte validity, per-site precision and anchors.
  The converted slopes are −nₓ/nᶻ and −nᵧ/nᶻ. A positive precision weights
  both available derivative rows. Mask out unmeasured normals. Active
  grazing or back-facing samples are errors. The default facing cosine
  threshold is 10⁻⁶. There is no smoothing penalty in this solver.
- `r.linearInto` takes `r.Image` with linear intensity, unit direction
  to the source and constant albedo. Power defaults to one, ambient
  to zero. The reference plane passes through the origin with specified
  slopes, defaulting to flat. The observation operator is identity. A data
  row requires both slopes. Missing measurements can have zero weight.
  Positive edge regularization still connects supported neighbors.
  G3 adds an optional packed [height prior](patches.md) relative to
  this plane. The solver then regularizes the correction to the prior
  and preserves its component means. The equations below use zero prior.
- `r.solveInto` accepts the tagged union of both problems. The default
  stencil is G1 forward with backward fallback. For periodic comparisons
  set `domain.periodic = true` on an unmasked rectangle of at least 3 × 3.
  The optional `.cubic_periodic` requires at least 4 × 4 and complete
  positive-weight normal measurements. Periodic reference planes must
  be flat. Open grids and cuts use the forward stencil.

Errors preserve output. `converged`, `iteration_limit` and `stagnated`
return the last finite projected estimate. A zero right-hand side is
checked before division. `no_information` returns zero correction when
there are no active measurement rows or positive anchors. Holes are
zero. The summary includes relative and absolute residuals, iterations,
operator applications, active observations, component counts and zero
diagonal sites. These are algebraic diagnostics. A small residual does
not establish geometric accuracy.

## Equations and checks

Normal integration solves for z minimizing

```text
½ ‖D z − g‖²_W + ½ ‖z − t‖²_B .
```

B is the diagonal anchor precision. The gauge uses the positive-weight
derivative graph and removes a constant on each unanchored component.
Each component with an anchor retains its absolute offset. Positive
weight magnitudes do not change the Euclidean projection.

The image baseline returns the reference plane plus u minimizing

```text
½ ‖L u − (y − F₀)‖²_W + ½ η ‖G u‖² + ½ λ ‖K u‖² .
```

L combines both axes with the [diffuse slope derivative](specification.md#4-which-detail-is-measured).
The derivative is zero in attached shadow. Defaults are η = 10⁻⁴ and
λ = 10⁻⁵. A periodic matched test predicts gain |L|² divided by
|L|² + ηQ + λQ², where Q is the sum of squared first-difference symbols.
The mixed curvature row has the √2 factor needed for Q².

[PCG](../src/solver/pcg.zig) uses the true Jacobi diagonal including the
shared center coefficient of the directional gradient. It projects residuals,
preconditioned residuals, search directions and products, then recomputes
the true projected residual before reporting convergence. The
[tests](../src/solver/tests.zig) cover an independent dense Givens QR
solution around a hole, independent sheet offsets, zero weights, a matched
Fourier mode, exact nulls, invalid inputs and iteration limits.

## Reproduce

```sh
zig build test
zig build test -Doptimize=ReleaseSafe
zig build reconstruct -Doptimize=ReleaseFast
zig build recover-cut -Doptimize=ReleaseFast
```

The [benchmark](../bench/reconstruction/recover.zig) writes
`zig-out/recovery.html` and `zig-out/recovery.csv`. The first phase
supplies the displayed profiles. All twelve draws contribute to the
summary. The CSV has 4,032 rows across eight scenes, six lighting settings,
12 phase draws and seven methods. Azimuth −1 denotes frontal light.
Inputs share phases across lighting and methods. The hit rule uses the
true primary bin only for scoring, amplitude within 20% and wrapped phase
error within 15°. Flat controls have no target. The CSV retains fallback
errors for abstentions and marks their status. Centered embossing matches
the RMS contrast of a separate 16-pixel training wave at 0° with a single
positive scale frozen before evaluation.
