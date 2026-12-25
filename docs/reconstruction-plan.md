# Implementation plan for geometric reconstruction

**Status** — [G1 geometry](geometry.md), [G2 integration and linear
reconstruction](recovery.md) and [G3 local quadratic alternatives](patches.md)
are implemented on main. [G4 through G8](dense.md) have experimental
implementations and measured results. The blind sign, physical resolution
and production performance claims remain unvalidated. The G0
benchmark covers periodic surfaces through [Atlas VII](signed.md).
Broader G0 fixtures and general image-to-depth inference remain open.

**First scientific deliverable.** Given a single linear exposure of a diffuse
surface, recover a signed height field without access to its frequency or
phase. Measure how much of a known shallow corrugation survives. Repeat with
different orientations, optical conditions and material knowledge. Publish
the failed cases, including the flat painted alternatives.

The [mathematical specification](specification.md) defines the model,
coordinates and objective. The [evidence review](evidence.md) identifies
the assumptions under which geometry is observable. The [evaluation
protocol](evaluation.md) defines the standard of evidence. This plan
turns those documents into reviewable changes and decisions.

## 1. Dependency order

| Stage | Depends on | Runnable result | Decision at review |
|---|---|---|---|
| G0 | Existing experiment | Synthetic fixtures, replay and trustworthy scorer | Can we distinguish recovered relief from a convincing error? |
| G1 | G0 | Camera geometry, masks, cuts and discrete operators | Do units, signs, boundaries and adjoints agree? |
| G2 | G1 | Normal integration and a calibrated linear image baseline | Which frequencies survive discretization and regularization? |
| G3 | G1 | Local quadratic patch estimator | Where does sharing a patch model overcome noise, and where does it bias detail? |
| G4 | G2 | Dense nonlinear calibrated reconstruction | What does nonlinear fitting recover beyond the linear baseline? |
| G5 | G3, G4 | Comparative study, optional coarse initialization and refinement | Which additions improve held-out signed geometry? |
| G6 | G4, evaluation controls | Partial and blind inference with explicit hypotheses | When should the library abstain? |
| G7 | G1, G4 | Pinhole reconstruction and held-out real image tests | Which synthetic conclusions survive physical capture? |
| G8 | Validated methods | Optimized Zig API, memory plan and release report | Can we preserve the validated results under production constraints? |

G3 and G4 are competing estimators. Neither must feed the other. Build one
common trial interface so they can run on identical observations. Keep G6
independent of any depth seed. A failure to recover blind global shape does
not block shipping a useful calibrated solver or integration library.

## 2. G0 begins with the measurement system

The [benchmark design](synthetic-benchmark.md) is the implementation contract
for G0. Deliver it in the following commit order. Each change includes a
small failing example for the property it protects.

| Change | Proposed files | Acceptance check |
|---|---|---|
| G0.1 | `bench/reconstruction/main.zig`, `case.zig`, `reference/surface.zig`, build target | Instantiate an orthographic plane and sinusoid. Return analytic depth, slopes, normals and validity. The smoke target runs offline. |
| G0.2 | `reference/light.zig`, `reference/sensor.zig`, `controls.zig` | Match all 15 original regression cells. Produce a true corrugation, painted twin and sign twin. Preserve the standalone experiment unchanged. |
| G0.3 | `score/profile.zig`, `score/geometry.zig`, `score/coverage.zig` | Detect known amplitude, sign, displacement, leakage, offset and abstention errors. A flat answer fails the nonzero mode. |
| G0.4 | `runner.zig`, `manifest.zig`, `report.zig` | Reorder trials, repeat one case from its record, compare numerical records and inspect a linked profile. Enforce the observation-only solver boundary. |
| G0.5 | `reference/optics.zig`, `reference/noise.zig`, sensor tests | Validate integration and blur independently. Check moments over many samples with declared statistical tolerances. Keep legacy capture mode separate. |
| G0.6 | Surface library, split manifests, aggregate scores and plots | Generate all 84 resolution cells, verify 8,400 distinct trial keys per track and check count conservation. Run controls before spending time on full solves. |

**First review artifact.** Show a period-eight sinusoid of amplitude 0.05,
its analytically matched painted sheet and the same image supplied to a
blind baseline. Include profiles of truth, flat answer and wrong-sign answer.
A reviewer should be able to explain every displayed number directly from
the case record. G1 can start after G0.4. Require G0.5–6 before reporting
bandwidth. Keep the exhaustive grid out of normal builds.

## 3. Zig architecture and ownership

Target Zig 0.16.0 and the existing package. Add modules as each feature
arrives. Keep the solver import graph independent of color tables, file I/O,
synthetic generation and the benchmark scorer.

| Path | Single responsibility |
|---|---|
| `src/plane.zig` | Shared checked views, element strides, subviews and overflow checks |
| `src/geometry/camera.zig` | Projection, coordinate units, normals and inverse gradients |
| `src/geometry/domain.zig` | Support, cuts, connected components and gauge projections |
| `src/geometry/operators.zig` | Differences, curvature and exact transpose products |
| `src/solver/pcg.zig` | Projected preconditioned conjugate gradients with explicit workspace |
| `src/solver/integrate.zig` | Weighted normal integration and linear directional inversion |
| `src/solver/patches.zig` | Small local least-squares problems, rank and candidate selection |
| `src/solver/dense.zig` | Image prediction, linearized forward and transpose actions |
| `src/solver/hypotheses.zig` | Alternative starts, light bank, sign ambiguity and nuisance projection |
| `src/geometry/pinhole.zig` | Log depth, normalized rays and anchor conversion |
| `src/reconstruction.zig` | Typed inputs, settings, workspace queries and result views |
| `bench/reconstruction/` | Independent fixtures, method adapters, metrics and reports |

Extract the existing private `color.View` only when geometry needs it.
Preserve `color.Depth`, `color.Mask`, `color.Target` and `color.Rect` as
compatible aliases. Characterize their validation first. Use read-only
input views and caller-owned output and scratch memory. Store normal
components in separate planes so algorithms can stream rows. Keep the
reference solver in f64. Convert to f32 at the visualization boundary.
No precision conversion belongs in the scorer by accident.

### Proposed public surface

- `geometry.normalsInto` accepts a camera, domain, depth variable and
  output normal planes. `geometry.integrateInto` accepts independent
  measured normals, weights, optional anchors and workspace.
- `reconstruction.workspaceRequirements` computes byte count, alignment
  and per-stage breakdown from dimensions, mode and requested outputs,
  using checked arithmetic. A caller can reuse storage between frames.
- `reconstruction.solveInto` takes a tagged problem, options, output
  views and scratch. Separate variants for calibrated, blind and refinement
  prevent a blind method from silently consuming anchor depth.
- A solve returns a small summary with termination reason, accepted and
  rejected steps, operator counts, cost by term, projected residual,
  valid and abstained counts and gauge metadata. Return dense diagnostics
  only when requested. Stream alternative hypotheses to a caller-provided
  sink if retaining them all would dominate memory.

Before writing, validate shapes, strides, finite calibration, units, weights,
nonoverlap preconditions and workspace size. Distinguish invalid arguments
from lack of information, numerical breakdown and iteration limits. Specify
which outputs are valid on early exit. Keep the last accepted finite iterate
for diagnostics and label it explicitly. A canceled run cannot publish a
partially updated frame. Keep names internal until a complete use case tests
the proposed API.

## 4. G1 — geometry that can be tested in isolation

1. Implement orthographic height with explicit lateral pitches. Use
   $n=(D_xz,D_yz,-1)/\| (D_xz,D_yz,-1)\|$. Verify rightward and downward
   positive slopes independently. For the front of a sphere, check signs
   against the analytic radius vector.
2. Represent four-connected support with right and down edge permissions.
   Missing geometry removes vertices. A missing observation removes only
   a data row. An explicit cut removes all stencils crossing that edge.
   Label components in stable raster order. Never classify a paint edge
   as a cut by default.
3. Implement the D, G and K operators from [specification §5](specification.md#5-reference-variational-problem).
   D uses forward differences with backward fallback. An unavailable axis
   invalidates the normal. G has one row per valid oriented edge. K includes
   intact axis triples and mixed cells. Generate forward and transpose
   coefficients from the same stencil enumerator. Keep tiny explicitly
   assembled matrices only in tests.
4. For every unanchored component project out its constant. On a regular
   grid the per-sample area is constant. For nonuniform weights use a
   consistent inner product or an orthonormal null-space construction.
   Do not apply an oblique projector inside Euclidean CG. A component with
   positive anchor information retains its offset. Recompute null spaces
   if zero integration weights disconnect the active operator.
5. Keep normals, gradients and graph cuts separate. A crease can join
   continuous heights with a discontinuous derivative. Do not turn it into
   two freely translating sheets.

**Gate.** Unit-scale affine functions give exact slopes within floating
tolerance. Constant heights have zero derivatives. Connected ramps,
singletons, narrow strips, holes, odd pitches and separate islands match
tiny matrices. For each operator A and random vectors test

$$
\frac{|\langle Ax,y\rangle-\langle x,A^Ty\rangle|}
{\max(1,\|Ax\|\,\|y\|+\|x\|\,\|A^Ty\|)} < 10^{-11}.
$$

Check projection idempotence, symmetry and preservation of anchored
components. Quantify the truncation error on smooth curved fields by
halving pitch over a fixed physical extent. Expect first-order convergence
for the one-sided gradient away from singularities. Never require exact
analytic curved normals from a finite stencil.

## 5. G2 — two linear problems, one solver

### G2.1 Independent normal integration

Start with the weighted least-squares problem

$$
\min_s \tfrac12\|W_g^{1/2}(Ds-g)\|^2+
\tfrac12\|W_b^{1/2}(Bs-t)\|^2.
$$

Convert valid camera-facing normals to slopes using the camera model.
Reject grazing rays and negative weights. Make any stabilizing penalty
explicit. Inspect the effective weighted graph for unconstrained variables.
Implement matrix-free PCG with a diagonal preconditioner. Apply the gauge
projection to residuals, preconditioned residuals, search directions and
the operator action. Test zero initial residual before dividing. Detect
nonpositive curvature, stagnation and nonfinite updates.

For a tiny independent oracle, assemble rows directly in the tests and
solve in reduced coordinates using dense QR. Verify relative residual and
solution against that oracle on well-conditioned instances. Include an
inconsistent circulation around a hole. The optimizer should minimize
the stated residual without introducing a seam.

**Gate.** On well-conditioned unit-scale test grids require relative residual
below $10^{-9}$ and relative depth error below $10^{-7}$ after the allowed
gauge correction, with absolute tolerances for zero solutions. Use stricter
test settings than production defaults. Verify anchored offsets survive,
and perturbing one cut component does not affect another without cross-cut
optical coupling.

### G2.2 First image-to-geometry result

Run three baselines on identical observations.

1. Flat constant height. It should win on genuinely flat controls.
2. Centered luminance embossing with one scale chosen on the development
   split. Freeze that scale before evaluation. This measures the cost of
   mistaking paint for geometry.
3. The calibrated directional inverse. Linearize the diffuse model about
   a **declared** reference plane. A flat reference is the default. Use
   the slope derivative $a$ in [specification §4](specification.md#4-which-detail-is-measured)
   to form $Lh=P(a_xD_xh+a_yD_yh)$. Solve

$$
\min_h \tfrac12\|W^{1/2}(Lh-(y-PF(s_0)))\|^2+
\tfrac{\lambda}{2}\|Kh\|^2+\tfrac{\eta}{2}\|Gh\|^2.
$$

Use the same PCG core and return $s_0+h$. Never feed the target wave
vector to this estimator. For the periodic unit test derive the reference
gain using the discrete symbol $(\exp(\mathrm{i}k_x h_x)-1)/h_x$ and its
y analogue. A matched discrete test isolates algebra. The independent
continuous renderer exposes real amplitude **and phase** bias. Keep both
experiments. A forward difference has a half-sample phase term that matters
at short wavelengths. If the continuous benchmark fails, test a staggered
or higher-order stencil against the same controls before tuning penalties.

**Gate.** Compare the matched linear response to the predicted gain, test
exact null modes, and publish the first empirical signed profiles on the
independent fixtures. Show both error and abstention. Avoid declaring a
period recoverable from a single successful phase.

## 6. G3 — local quadratic alternatives

Use coordinates centered on each patch and scaled by radius. Fit five
coefficients, two slopes and three symmetric Hessian entries. The additive
height is absent from shading. Convert fitted derivatives back to physical
units before comparing patch sizes.

- Begin with 9, 17 and 33 pixel windows. Exclude footprints crossing a
  declared cut. Record effective support, residual, numerical rank and the
  smallest-to-largest singular value ratio of the whitened Jacobian.
- Solve the tiny damped least-squares step with pivoted QR. Check rank
  diagnostics against a small SVD oracle. Keep multiple plausible starts,
  including opposite curvature signs. A singular patch should expose its
  ambiguity even when damping gives a numerical answer.
- Choose scale using held-out **image samples within the patch** plus
  conditioning. Do not consult ground-truth geometry. With correlated
  blur, separate fit and validation samples by the optical support radius.
- Compare the center slope field before and after G2 integration. Combine
  overlapping estimates only when signs agree within tolerance. Flag
  disagreements. Benchmark the effect of patch size on lost bandwidth.

**Gate.** Accurate recovery of a noiseless identifiable quadratic under
the model, rank loss on degenerate patches, and explicit comparisons
against G2 on the same held-out conditions. Retain the patch method as
an independent baseline if it does not improve initialization or accuracy.

## 7. G4 — dense nonlinear calibrated reconstruction

Implement [specification §§5–6](specification.md#6-numerical-procedure)
in separately testable layers. Start with identity optics and known
constant reflectance. Add spatial material maps and a measured blur
operator only once the identity case passes.

| Change | Implementation | Required evidence |
|---|---|---|
| G4.1 | Full image prediction, clamped directional shading and weighted residuals | Hand-computed patch values, shadow behavior and constant preservation |
| G4.2 | Jacobian-vector and transpose-vector operations | Adjoint test on holes, cuts and masks. Centered derivative checks away from shadow kinks |
| G4.3 | Pseudo-Huber objective, gradient and frozen robust weights | Agreement with directional objective derivatives and a small dense system |
| G4.4 | Damped Gauss–Newton, projected PCG and Armijo backtracking | Accepted steps decrease the true objective, rejected steps leave the accepted state unchanged |
| G4.5 | Multiple starts, hypothesis records, failure status and optional diagnostics | Opposite frontal solutions survive. No-evidence islands and exhausted budgets remain identifiable |
| G4.6 | Optics with explicit boundary extension and its transpose | Impulse and dot-product tests including a blur footprint straddling a geometric cut |

Sweep finite-difference step sizes and check the expected decrease before
roundoff dominates. Target best relative derivative error below $10^{-6}$
on well-scaled smooth fixtures. Test the specified inactive derivative at
the clamp separately. A symmetric blur kernel does not imply a symmetric
finite-image operator when boundary extensions differ.

Keep one accepted state, one trial state and reusable PCG buffers. Store
reasons for step rejection. Monitor data, slope, curvature and anchor costs
individually. If repeated starts disagree at similar residual, return the
disagreement. A smaller penalty alone does not demonstrate better geometry.

**Gate.** Publish gain, phase, false relief, normal error, coverage and cost
against G2 and G3. Include exact twins and fixed texture controls. Require
a declared improvement on the chosen development objective before promoting
a new default. Reserve the locked evaluation split for reporting.

## 8. G5 — initialization, scale and depth refinement

First compare flat, linear and quadratic starts without a pyramid. Add a
coarse-to-fine path only if slow convergence or lost low-frequency structure
justifies it. Blur before decimation, update pitch and intrinsics, preserve
physical height units and use component-aware restriction and prolongation.
Avoid merging disconnected sheets. Never average normals as a substitute
for differentiating the new geometry. Evaluate the final native-grid objective.

Use independent synthetic anchors with controlled sparsity, noise, bias
and holes for the refinement track. If an observation is a low-resolution
footprint, model its averaging and sampling explicitly in B and its transpose.
Do not count interpolation of one coarse observation as many independent
anchors. Compare with the unchanged seed and a geometry-only interpolant.

**Gate.** Report resulting depth error at measured points and withheld points,
frequency response, false texture transfer and sensitivity to erroneous
anchors. Reject added complexity that improves only image residuals.
Report seeded results separately from single-exposure recovery.

## 9. G6 — how far can a single uncalibrated image take us?

Remove information in controlled steps. First perturb light direction at
fixed material, then vary unknown albedo, then combine the two. Add
grayscale printing, color changes, saturation, shadows and gloss one
factor at a time. Measure the gap between an allowed material family
and a misspecified one.

Use the proposed 25-direction bank from [specification §7](specification.md#7-blind-baseline-and-output-contract).
Retain lateral reversal pairs. For each hypothesis record optimization
status, residual and penalty separately. Evaluate all settings on development
data before freezing the candidate policy. Report oracle-best scores only
as labeled upper bounds on candidate quality. The primary result is the
choice possible from the observation alone.

On small patches project the whitened derivative of a candidate detail
mode off the span of allowed nuisance changes. Use orthogonal factors
instead of a dense projection matrix. Include albedo, lighting and other
free shape modes as declared. Report directional sensitivity, residual,
hypothesis spread and coverage separately. A free scalar albedo on each
lit pixel eliminates local evidence in the unrestricted scalar model.
The painted twin is a permanent regression case for this limit.

**Gate.** Return an explicit ambiguous result for observationally identical
opposite-sign hypotheses. If the library outputs a preview anyway, record
the convention selecting it. Evaluate error versus retained coverage.
A result conditioned on a fixed light and uniform paint must be labeled
as such even when it looks plausible. Do not market blind metric depth
or a universal minimum feature size.

## 10. G7 — perspective and real captures

Use normalized pinhole coordinates and log depth as specified in
[the camera model](specification.md#2-coordinates-and-gauge). Test the
gradient of log depth on ray-plane intersections, the scale gauge and
normals on a sphere before integrating perspective into G4. Provide
separate conversion for anchor uncertainty in log units.

Follow the [real-image protocol](evaluation.md#real-images). Keep reference
exposures out of inference. Start with single measured-light frames of
diffuse objects. Stratify by material, calibration, exposure and reference
quality. Report registration error and reference bandwidth. For metric
microrelief claims require a physical target with independent profilometry,
a flat printed control and calibrated magnification. Keep external datasets
out of routine builds. Document provenance and access terms before adding
optional importers.

**Gate.** Publish examples where real data disagree with the synthetic
prediction and identify which assumption broke. Restrict release claims
to the tested regime and include failures.

## 11. G8 — performance and delivery

Start timing at G0. Keep a deterministic scalar f64 implementation for
differential testing. Measure generator, estimator, scoring, colorization
and I/O separately. The [preview timings](performance.md) provide no
estimate of solver speed.

- Count operator applications, accepted steps, PCG iterations, bytes read
  and written per stencil, workspace high-water mark and hypotheses tried.
  Report median and p95 with warm-up, trial count, CPU, thread count,
  build mode, dimensions and input hashes.
- A 3840 × 2160 f64 plane occupies 63.28 MiB. Twelve such planes occupy
  759.38 MiB before masks, labels or outputs. Document live ranges and
  buffer reuse before adding persistent fields. Stream reference generation
  in rows with halos. Do not materialize a supersampled 4K scene by default.
- Bound temporary allocations outside all inner loops. Never form a dense
  pixel-by-pixel normal matrix. Compare a diagonal preconditioner with
  multigrid only after observing iteration growth with resolution.
- Profile 256², 1080p and 4K fixtures separately. Try fused stencil passes,
  SIMD and fixed-order parallel reductions in isolated changes. Transpose
  scatter needs disjoint ownership or an equivalent gather. A local image
  edit may affect an entire connected solve. A dirty rectangle is safe for
  colorization but generally insufficient for reconstruction.
- Compare mixed precision to f64 on identical inputs. Report worst changes
  in signed gain, phase, normal error, convergence, ambiguity and false
  relief before changing defaults. Keep deterministic replay available.

**Release gate.** Tests run in Debug and ReleaseSafe. Confirm the external
consumer imports the package, errors leave outputs in the documented state,
and workspace estimates bound actual allocations. Provide a headless
observation-to-depth example, scalar results, signed residual plots and
a benchmark report with reproducible commands. Mark each operating regime
experimental until its own controls pass. Release useful components
independently when broader inference remains unresolved.
