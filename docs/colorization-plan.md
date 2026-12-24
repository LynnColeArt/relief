# Implementation plan for false-color depth previews

**Status** — Stages 1–6 implemented for Zig 0.16.0. See the [performance report](performance.md). See the
[working API](../README.md#colorize-a-depth-plane). See also the [palette gallery](../README.md#compare-palettes),
[automatic range fitting](../README.md#fit-once-and-reuse),
[custom ramps](../README.md#custom-ramps) and
[depth transfers](../README.md#depth-transfers). The API below records the
original proposal. Implemented mappings borrow custom points and caller-owned
CDF storage to avoid allocation or copying large tables.

The first release should let a painting application display a floating-point
depth plane, change the palette interactively and repaint only a brush's dirty
rectangle. The same mapping should produce a legend, a full export and a
preview tile. A headless example will demonstrate this before the depth
estimator exists.

The visual reference is a lake with a sailboat, distant mountains and a sky.
The important features are a red foreground, a mint transition across the
water, saturated blue distance and a crisp interruption at the sail. The
palette below is an original approximation. The example will use synthetic
geometry and will require no screenshot or application assets.

## 1. First usable milestone

Ship a single importable module named `relief`, a test target and a
`zig build preview` example. A caller supplies an immutable depth plane, an
explicit range and writable RGBA8 storage. The first two palettes are
`inlet` and `grayscale`. Support reversal, a validity mask, padded rows,
subviews and a reusable mapping. No allocator is needed to render.

The first demo is complete when someone can change the range, repaint a
rectangle and compare its bytes against the corresponding full-frame result.
A second demo should change the palette while preserving every input bit,
including invalid samples. Automatic range selection and advanced color
spaces can then land independently.

Keep these responsibilities outside this module.

- The estimator determines depth, camera conventions and component gauges.
- The editor owns geometry changes, history, selection, reveal, haze and compositing.
- The host decides when to refit a range and where to save an image.
- Normal encoding, curvature, ambient occlusion and relighting require separate
  definitions and tests. A normal is a vector. Coloring a scalar does not encode one.

## 2. Data contract

Follow the [reconstruction convention](specification.md#2-coordinates-and-gauge).
Increasing depth means farther away. Map the lower bound to palette position
zero. Palette reversal changes colors only. It never changes depth, labels,
units or hit testing.

| Concept | Proposed representation | Invariant |
|---|---|---|
| Depth | Read-only slice of `f32` with width, height and row stride | Stride counts samples. Values may be signed. |
| Validity | Optional read-only `u8` plane with its own stride | Zero excludes a sample. Nonzero permits finite depth. |
| Target | Writable slice of four-byte RGBA pixels with independent stride | Straight alpha and sRGB color bytes in R, G, B, A order |
| Bounds | Two finite `f64` values in source units | Manual bounds strictly increase. A fitted constant has its own state. |
| Palette | Named preset or borrowed sequence of position and RGB8 pairs | Positions are finite, strictly increasing and span exactly 0 to 1. |
| Mapping | Immutable fitted range, transfer and color table | Owns derived state. Borrows no source pixels or custom stops. |

Accept an empty view as a rendering no-op. Automatic fitting on empty or
entirely invalid data returns `NoValidSamples`. An explicit range can render
an entirely invalid image. Masked samples, NaNs and both infinities use
transparent black by default, with a configurable replacement pixel.
Preserve valid zero, negative height and arbitrarily small finite differences.

For nonempty planes check stride ≥ width and checked arithmetic for
`(height - 1) * stride + width`. Validate matching logical dimensions before
writing. Reject invalid settings, overflow and undersized storage without
partial output. Require nonoverlap between writable pixels and inputs.
Document aliasing as a caller precondition. Leave padding untouched.

A relative orthographic field may have an arbitrary offset. Perspective
log depth is already transformed. Display either directly with accurate
labels. Applying a physical reciprocal or logarithm requires positive
linear camera depth. Unanchored components can have unrelated offsets.
The application must show component-specific ranges or warn that global
colors cannot establish relative distance between them.

## 3. Proposed API and lifetime

These names describe intended usage and may change during implementation.

```zig
const relief = @import("relief");
const color = relief.color;

const range = try color.fit(depth, mask, .{ .fixed = .{
    .near = 0.0,
    .far = 1.0,
} });
const palette = try color.Palette.init(.inlet, .srgb);
const mapping = try color.Mapping.init(range, .linear, false);
try color.renderInto(depth, mask, target, &mapping, &palette);
```

| Operation | Responsibility | When to repeat |
|---|---|---|
| `fit` | Resolve numeric bounds from settings and optional frame statistics | On explicit refit or changed bounds |
| `Palette.init` | Validate stops, interpolate and quantize the table | On palette or color-space change |
| `Mapping.init` | Validate the transfer against the range and precompute constants | On range, transfer or direction change |
| `mapping.position` | Map one valid scalar to a palette coordinate | For legends, inspection and the reference renderer |
| `renderInto` | Validate views and write pixels | For each frame or dirty rectangle |

Keep palette storage separate from mapping constants so range edits do not
rebuild the palette. Pass large tables by pointer. If an allocating convenience
wrapper is later justified, it should call the same renderer and return a
single owned buffer with a documented release method. Keep the borrowed path
as the reference API.

For hover readout use the original scalar. RGB quantization, clipping and
flat transfer intervals destroy information. A color picker cannot reconstruct
the original depth. A brush writes source units and invalidates an image region.

## 4. Scalar mapping

For bounds $a<b$ clamp the finite source value to $d=\min(b,\max(a,z))$.
Set $u=(d-a)/(b-a)$. Evaluate a monotone transfer $v$ and finally use
$t=v$ or $t=1-v$ when reversed. Clamp roundoff before table indexing.
Use double precision for the reference path including subtraction of opposite
extreme finite floats. Avoid an arbitrary epsilon that flattens shallow relief.

| Transfer | Definition | Constraints and intent |
|---|---|---|
| Linear | $v=u$ | Default for relative geometry |
| Gamma | $v=u^g$ | Finite $g>0$. Values above one expand the near-colored region. |
| Log depth | $v=\log(d/a)/\log(b/a)$ | Positive linear depth bounds. Use log1p for close endpoints. |
| Inverse depth | $v=(b/d)u$ | Positive linear depth bounds. Equivalent to normalized reciprocal depth with near at zero. |
| Custom | Linear interpolation of normalized control points | Strictly increasing input, nondecreasing output, endpoints (0,0) and (1,1) |
| Equalized | Cumulative fraction of samples in the fitted distribution | Explicit exploratory mode. Equal color steps need not mean equal depth steps. |

Validate transfer compatibility before rendering. For log and inverse modes
exclude nonpositive observations from fitting and render them as invalid.
Make the domain policy explicit in the fitting settings and check it again
when building the mapping. For a constant automatic range use the midpoint
color for valid samples equal to the constant, with lower and higher future
values mapped to the endpoints until refit. An invalid manual range is an error.

### Range selection

1. **Fixed** uses caller bounds without reading the image. Prefer this for
   comparisons, animations, tiled rendering and active painting.
2. **Min/max** scans valid samples once. Record the valid count and extrema.
3. **Percentiles** use exact order statistics first. For sorted valid samples
   $x_0,\ldots,x_{n-1}$ define $Q(p)=x_{\lfloor p(n-1)\rfloor}$. Require
   finite $0\le p_l<p_h\le1$. A collapsed percentile interval falls back
   to the valid extrema and records that fallback. A constant field stays constant.
   Expose workspace requirements before fitting. A sorted caller-owned copy
   is the test oracle. For large frames select both ranks by four most-significant-byte
   radix passes over finite float keys, sharing common prefixes. Canonicalize signed
   zero, complement negative bit patterns and flip the sign bit for nonnegative
   values. Check equivalence to the sorted oracle including duplicates.
4. **Equalization** is a later option. Bin clamped samples into 4,096 uniform
   intervals, with the upper endpoint in the last bin. Use the inclusive CDF
   minus the first occupied CDF value, normalized by the remaining mass.
   If only one bin is occupied, fall back to linear mapping. Store the frozen
   CDF alongside the mapping. Indicate equalization in the legend.

Show clipping counts on request. Keep diagnostic scans optional for fixed
ranges. Never independently fit tiles. During a stroke freeze both the range
and any histogram. A changed global mapping invalidates the entire preview.

## 5. Color construction

Start with the following sRGB stops. Encoded sRGB interpolation reproduces
the stop colors directly and keeps the initial style easy to tune.

| Position | Inlet RGB | Intended region |
|---:|---|---|
| 0.00 | `#FF0000` | Nearest water |
| 0.25 | `#CC803D` | Warm foreground |
| 0.50 | `#80FF80` | Mint transition |
| 0.75 | `#4066BF` | Distant water |
| 1.00 | `#0000FF` | Sky and horizon |

The baseline table contains 4,096 RGB8 entries at $i/4095$. For coordinate
$t$ sample index $\lfloor4095t+0.5\rfloor$. Quantize each clamped output
channel by rounding half up to the nearest byte. Endpoints are exact.
The even table size places 0.5 between entries. Test interior stops in the
continuous evaluator and compare table output at its actual sample positions.
A 12 KiB table is the initial design point. Compare alternatives before
optimizing for cache behavior. Valid output alpha is 255.

| Palette group | Implementation and validation |
|---|---|
| Inlet and grayscale | Original stops. Use grayscale for scalar ramp tests. |
| Viridis, Magma, Plasma and Inferno | Pin the [original BIDS tables](https://github.com/BIDS/colormap/blob/master/colormaps.py), record revision, attribution and CC0 notice. Verify the 256 reference samples. |
| Turbo | Pin [Anton Mikhailov's table](https://gist.github.com/mikhailov-work/ee72ba4191942acecc03fe6da94fc73f). Preserve Google attribution, Apache 2.0 license and conversion notes. |
| Jet and Spectral | Specify the exact variant, direction, source and redistribution terms before including data. Do not silently substitute another rainbow ramp. |
| Custom | At least two validated stops. Compile once and release the caller's stop storage immediately after construction. |

Ship data in the package without runtime downloads. Keep native ordering
for named palettes. The initial example uses Inlet near-red. Turbo users
can select reversal for warm near colors. A qualitative palette may suggest
boundaries in a smooth surface. Include grayscale and numeric ticks for
inspection.

Add linear-light RGB and Oklab interpolation after the reference path.
Decode sRGB, interpolate in the selected space, convert back to linear RGB,
clip to gamut, encode sRGB and quantize once. Document gamut clipping and
verify neutral ramps and standard color vectors. Never apply the image
transfer curve to depth values.

## 6. Host interaction and example

The reference scene uses a unit square with vertical coordinate increasing
downward. Set the horizon at 0.54. Use depth 1 for the sky, overlapping
mountain silhouettes around 0.90–0.98 and a water plane varying from 1 at
the horizon to 0 at the bottom. Rasterize a triangular sail and narrow hull
around depth 0.58 on top of the water. Place the hull where the underlying
water is farther away. Derive the mask and depths analytically at pixel centers.
Keep antialiasing in the presentation layer so the depth discontinuity remains
testable. This is an illustration of relative depth, without a physical camera fit.

Generate a color preview, grayscale reference and labeled numeric legend
using the same mapping. Use a small PPM writer in the example only, with a
documented matte for invalid pixels. Print tick labels and their RGB values
to the terminal. A second pass changes a bounded rectangle and asserts that
all untouched pixels remain identical. Write generated files under `zig-out/`.

For an editor, a reveal slider clips the composited preview. Moving it should
not recompute depth or refit a range. A linked comparison shares one mapping
and palette. A brush stroke changes the underlying plane, then schedules
only dirty tiles. The application retains a snapshot of the mapping and
palette for each in-flight frame and discards stale results after settings
change. A synchronous CPU implementation comes first.

## 7. Implementation order and review gates

Each row should be a separately reviewable commit with tests. The paths
are proposed boundaries. Split files only when the responsibilities exist.

| Step | Changes | Exit condition |
|---|---|---|
| 1 | Add `build.zig`, package manifest, `src/root.zig` and `src/color.zig`. Export views and validation. | A consumer can import `relief`. `zig build test` also runs the existing corrugation experiment. |
| 2 | Implement fixed linear mapping, Inlet, grayscale and the scalar renderer. Add `examples/preview.zig`. | `zig build preview` renders the lake and legend. Mask, reversal, padding and dirty-region tests pass. |
| 3 | Add `src/color/range.zig` for min/max and percentile selection. | Compare against a sorted oracle. Test empty, constant, outlier-heavy and extreme fields. |
| 4 | Add `src/color/palette.zig` for custom stops, named tables and interpolation. | Source data and notices are reviewable. Reference colors, endpoints and reversal pass. |
| 5 | Add `src/color/transfer.zig` for gamma, log, reciprocal, custom and equalized mappings. | Monotonicity, domain errors, frozen CDF and numeric legend tests pass. |
| 6 | Add benchmark target, host integration notes and a small gallery. | ReleaseSafe matches reference tests. Publish measured costs and error before choosing optimizations. |

Steps 1–2 are the first usable milestone. Steps 3 and 4 can proceed independently.
Equalization depends on range fitting. Preserve a dependency-free build and
defer GPU support, worker scheduling and codec integration to demonstrated needs.

## 8. Verification and performance

Use `zig fmt --check`, Debug and ReleaseSafe tests on every change. Keep the
numeric oracle independent of the optimized path. Include these regression cases.

- Fixed [0,1] grayscale at negative, zero, midpoint, one and above-range
  depths gives bytes 0, 0, 128, 255, 255. Reversal swaps endpoints.
- On [1,9], log depth maps 3 to 0.5 and reciprocal depth maps 1.8 to 0.5
  within floating-point tolerance. Gamma two maps normalized 0.5 to 0.25.
- A constant image, one finite value surrounded by NaNs, signed zero,
  adjacent floats and opposite extreme finite floats all follow the documented
  fitting policy. Invalid inputs never index a palette.
- Compare whole-frame and randomly partitioned renders byte for byte with
  odd strides, independent mask padding and sentinel bytes around each view.
  Hash source bytes before and after rendering. Exercise mismatched shapes,
  invalid stops, overflow and invalid transfer settings before any writes.
- Check a smooth ramp, a step edge, the painted flat control and a shallow
  sinusoid. A constant depth plane remains a single color regardless of
  the source photograph. No extra geometry enters through the preview.
- Verify all built-in tables against pinned source values. Compare continuous
  interpolation to sampled lookup separately from the display quantization
  error. Report maximum per-channel error for each palette.

Measure range fitting, palette construction and rendering separately on
256², 1920×1080 and 3840×2160 planes plus small brush rectangles. Record
CPU, Zig version, optimization mode, warm-up, median and p95 time, pixels
per second, peak scratch storage and output checksum. Include contiguous
and padded rows, invalid masks and both repeated and changing mappings.

Reading one float and writing one RGBA pixel costs at least eight bytes per
sample before masks or cache effects. At 3840×2160 that is about 63.3 MiB
per full redraw. The first optimization to evaluate is avoiding the redraw.
Keep the scalar implementation as the correctness reference. Introduce
SIMD or threading only after profiling and comparing output on boundary cases.

## 9. Definition of done

The public README includes a tested example, build commands, a palette strip,
a labeled scene preview and a warning about comparing independently fitted
ranges. A caller can render into its existing buffer with no hidden allocations,
reuse the same mapping across tiles, recover exact depth on hover from the
source and change every visualization setting without modifying geometry.
The results are evaluated as display transforms. Geometric accuracy remains
the subject of the [reconstruction evaluation](evaluation.md).
