# G1 · Orthographic geometry

The `relief.geometry` module maps known heights to normals and supplies
the linear operators used by the [reconstruction plan](reconstruction-plan.md).
It uses f64 throughout. The library borrows all buffers and does no allocation,
file I/O or synthetic generation. The benchmark estimators remain separate.

## Try the cut experiment

Run `zig build geometry` with Zig 0.16 or 0.17 and open `zig-out/geometry.html`.
The [example](../examples/geometry.zig) calls the public module twice and
embeds both normal fields in an offline viewer. The browser uses 8-bit
display copies for relighting. All geometry and topology calculations
take place in Zig before display quantization.

![Known depth, normals and diffuse shading](geometry.png)

The surface uses Atlas VII's (4,0), (1,3) and (−6,1) frequencies with
larger amplitudes for visibility. A curved boundary separates copies of
the waves offset by 1.2 depth units. An interior disk has no support.
The grid spans 32 lateral units with 384 samples per side.

| Explicit cut | Components | Valid normals | G rows | K rows |
|---|---:|---:|---:|---:|
| Off | 1 | 144,109 | 287,320 | 429,633 |
| On | 2 | 144,109 | 286,787 | 428,035 |

Turning the cut off connects samples across the step. It creates a steep
strip in the normals even though the underlying waves have matching slopes.
With the cut on, the two offsets disappear from every derivative. The
narrowing or reversal of the stencil can still change truncation error.

## Compute normals

```zig
const g = @import("relief").geometry;

pub fn example() !void {
    const camera = g.Camera{ .pitch_x = 0.5, .pitch_y = 1 };
    const domain = g.Domain{ .width = 2, .height = 2 };
    const height = g.Height{
        .data = &.{ 0, 0.5, 2, 2.5 },
        .width = 2, .height = 2, .stride = 2,
    };
    var x: [4]f64 = undefined;
    var y: [4]f64 = undefined;
    var z: [4]f64 = undefined;
    var valid: [4]u8 = undefined;
    const count = try g.normalsInto(camera, domain, height, .{
        .x = .{ .data = &x, .width = 2, .height = 2, .stride = 2 },
        .y = .{ .data = &y, .width = 2, .height = 2, .stride = 2 },
        .z = .{ .data = &z, .width = 2, .height = 2, .stride = 2 },
        .valid = .{ .data = &valid, .width = 2, .height = 2, .stride = 2 },
    });
    if (count != 4) return error.MissingNormal;
    const n = g.Normal{ .x = x[0], .y = y[0], .z = z[0] };
    const slope = try n.slopes(1e-6); // (1, 2)
    _ = slope;
}
```

X increases rightward, Y downward and Z away from the camera. Lateral
pitches are positive and in the same units as height. The facing normal
is the normalized vector (Dₓz, Dᵧz, −1). The inverse divides the first two
coordinates by −nᶻ. Its argument is the minimum accepted facing cosine,
exclusive, and must lie in [0,1). Grazing or back-facing normals are rejected.

All views use strides in elements. Pass disjoint backing slices for
writable planes, including padding. Shape, pitch, storage, aliasing and
finite supported heights are checked before writing. Padding is untouched.
A missing axis or unrepresentable slope yields a zero vector and validity
byte 0. Otherwise the byte is 1. The return value counts valid normals.

## Topology and linear operators

A domain accepts optional byte planes `support`, `right` and `down`.
Nonzero entries permit the vertex or its outgoing edge. Omitted masks
permit everything inside the grid. Both endpoints of an edge must exist.
A crease can retain an edge across a slope change. A missing observation
can have zero measurement weight while the surface stays connected.

Construct `g.Operator.init(.D, camera, domain)`, replacing `.D` with
`.G` or `.K` as needed. Keep the masks alive and immutable. The operator
stores dimensions, row count and calibration, with no per-row storage.
Its columns address the full packed raster, including holes. The rows
are compact and ordered by site in raster order, then by term.

| Kind | Terms per site | Rule |
|---|---|---|
| D | x, y | Forward first difference, otherwise backward with the same orientation. Keep each available axis. |
| G | x, y | Each positive-axis edge once. |
| K | xx, yy, xy | Intact forward triples and cells with all four edges. The mixed difference carries a factor of √2. |

First differences divide by the corresponding pitch. Pure second
differences divide by squared pitch and mixed differences by the pitch
product. Row coefficients in index order are (−1,1), (1,−2,1) and
(1,−1,−1,1) before scaling. A D row's measurement site can differ from
the first vertex on a backward stencil. Both ends of a two-pixel strip
can refer to the same edge. Neither yields a complete 2D normal alone.

- `op.apply(z, rows)` and `op.transpose(rows, z)` overwrite disjoint
  packed slices of exactly `op.columns` and `op.rows` elements. Holes
  contribute nothing. The transpose zeros unsupported columns. These
  linear kernels assume finite active values and representable arithmetic.
- `var it = op.iterator();` followed by `it.next()` gives the identical
  row stream for assembling weights or inspecting stencils. Each row
  exposes `site`, `term`, `scale` and `indices[0..row.len()]`.
  For a normal constraint zero both row weights at a site lacking
  either derivative. Additional missing observations affect only their
  measurement rows.

## Height offsets

`g.Gauge.initInto(op, weights, anchors, labels, components)` takes D or G.
Reserve one `usize` label and one `g.Component` per column for the worst
case of isolated sites. Optional nonnegative finite row weights default
to one. Optional nonnegative finite anchor precisions live on raster sites
and default to zero. Positive anchors on holes are invalid. All scratch
buffers must be disjoint from each other and from inputs.

The active edges have positive weight. Components are numbered from zero
by first raster occurrence and holes get `g.absent`. Rebuild the gauge
when active edges, support or anchor status change. The gauge tracks
constant null modes only. It cannot remove additional ambiguities in a
directional inverse or infer the offset between isolated sheets.

`gauge.project(v)` operates in place on a packed raster, sets holes to
zero, preserves anchored components and subtracts the arithmetic mean
on every free component. The mean uses compensated summation. Uniform
pitches give constant area per sample. Positive weight magnitudes affect
the objective, never the Euclidean projector. The component scratch is
mutated, so concurrent projections need separate scratch.

## Review gate

The [tests](../src/geometry/tests.zig) compare D, G and K with independently
assembled matrices for 864 cases including empty grids through 5 × 5,
singletons, strips, random holes, cuts and unequal pitches. The normalized
adjoint residual must be below 1e−11. Other tests check affine ramps,
constant fields, padding, independent offsets, projection symmetry and
idempotence, anchored components and changes in active weights.

For a front hemisphere of radius 2 over [−0.5,0.5]² the reference normal
is the radial unit vector. The error below is the root mean square of
the Euclidean normal-vector difference over every sample, edges included.

| Grid | Pitch | RMS error | Previous error / current |
|---|---:|---:|---:|
| 17 × 17 | 1/16 | 0.02236956 | — |
| 33 × 33 | 1/32 | 0.01117994 | 2.0009 |
| 65 × 65 | 1/64 | 0.00558835 | 2.0006 |

Halving pitch halves the error, as expected for one-sided differences.
The next stage integrates independently measured normals into heights.
