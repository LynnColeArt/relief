//! Orthographic height geometry. All memory is borrowed from the caller.
const std = @import("std");
const plane = @import("plane.zig");
const camera = @import("geometry/camera.zig");
const domain = @import("geometry/domain.zig");
const operators = @import("geometry/operators.zig");
const gauge = @import("geometry/gauge.zig");

pub const Camera = camera.Camera;
pub const perspective = @import("geometry/pinhole.zig");
pub const Normal = camera.Normal;
pub const Slope = camera.Slope;
pub const Domain = domain.Domain;
pub const Mask = domain.Mask;
pub const Axis = domain.Axis;
pub const Operator = operators.Operator;
pub const Row = operators.Row;
pub const Term = operators.Term;
pub const Kind = operators.Kind;
pub const Gauge = gauge.Gauge;
pub const integrateInto = @import("solver/integrate.zig").integrateInto;
pub const Component = gauge.Component;
pub const absent = gauge.absent;

pub const Height = plane.View([]const f64);
pub const Field = plane.View([]f64);
pub const Validity = plane.View([]u8);
pub const Normals = struct {
    x: Field,
    y: Field,
    z: Field,
    valid: Validity,
};

fn checkOutputs(dom: Domain, z: Height, out: Normals) !void {
    const names = comptime std.meta.fieldNames(Normals);
    inline for (names, 0..) |name, i| {
        const v = @field(out, name);
        try dom.checkShape(v);
        try dom.checkOutput(v.data);
        try plane.disjoint(z.data, v.data);
        inline for (names[0..i]) |earlier| try plane.disjoint(@field(out, earlier).data, v.data);
    }
}

fn difference(z: Height, pair: [2]usize) f64 {
    const a, const b = pair;
    if (z.stride == z.width) return z.data[b] - z.data[a];
    return z.row(b / z.width)[b % z.width] - z.row(a / z.width)[a % z.width];
}

fn sample(dom: Domain, z: Height, i: usize, dx: f64, dy: f64) ?Normal {
    const x = dom.difference(i, .x) orelse return null;
    const y = dom.difference(i, .y) orelse return null;
    const p = difference(z, x) * dx;
    const q = difference(z, y) * dy;
    if (!std.math.isFinite(p) or !std.math.isFinite(q)) return null;
    return camera.fromSlopes(p, q);
}

/// Return the number of valid normals. Supported heights must be finite.
/// Missing stencils or unrepresentable slopes produce (0,0,0) and validity 0.
/// All four output planes must be disjoint from inputs and each other.
pub fn normalsInto(cam: Camera, dom: Domain, z: Height, out: Normals) !usize {
    try cam.validate();
    const n = try dom.validate();
    try dom.checkShape(z);
    try checkOutputs(dom, z, out);
    if (n == 0) return 0;
    for (0..dom.height) |y| for (z.row(y), 0..) |v, x| {
        if (dom.contains(y * dom.width + x) and !std.math.isFinite(v)) return error.NonFinite;
    };
    var count: usize = 0;
    for (0..dom.height) |y| {
        const xs = out.x.row(y);
        const ys = out.y.row(y);
        const zs = out.z.row(y);
        const valid = out.valid.row(y);
        for (0..dom.width) |x| {
            const normal = sample(dom, z, y * dom.width + x, 1 / cam.pitch_x, 1 / cam.pitch_y);
            const v = normal orelse Normal{ .x = 0, .y = 0, .z = 0 };
            xs[x] = v.x;
            ys[x] = v.y;
            zs[x] = v.z;
            valid[x] = @intFromBool(normal != null);
            count += valid[x];
        }
    }
    return count;
}

test {
    _ = perspective;
    _ = @import("geometry/tests.zig");
}
