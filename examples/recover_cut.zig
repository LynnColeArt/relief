//! G1's physical scene sampled at 64². No periodic boundaries or truth anchors.
const std = @import("std");
const lib = @import("relief");
const g = lib.geometry;
const r = lib.reconstruction;
const scene = @import("geometry.zig");
const side = 64;
const n = side * side;
const pitch = 0.5;
const Tile = [n]f64;
fn coord(i: usize) f64 {
    return (@as(f64, @floatFromInt(i)) + 0.5) / side;
}
fn plane(comptime T: type, data: anytype) T {
    return .{ .data = data, .width = side, .height = side, .stride = side };
}
fn squared(x: f64) f64 {
    return x * x;
}

// Differentiate the three continuous G1 waves in physical coordinates.
fn normal(x: f64, y: f64) [3]f64 {
    const tau = 2 * std.math.pi;
    const a = -0.36 * tau / 32.0 * @sin(tau * 4 * x + 0.72);
    const b = -0.19 * tau / 32.0 * @sin(tau * (x + 3 * y) + 0.1);
    const c = -0.11 * tau / 32.0 * @sin(tau * (-6 * x + y) + 1.3);
    const p = 4 * a + b - 6 * c;
    const q = 3 * b + c;
    const len = @sqrt(1 + p * p + q * q);
    return .{ p / len, q / len, -1 / len };
}

pub fn main(init: std.process.Init) !void {
    var truth: Tile = undefined;
    var mask: [n]u8 = undefined;
    var right: [n]u8 = undefined;
    var down: [n]u8 = undefined;
    var x: Tile = undefined;
    var y: Tile = undefined;
    var z: Tile = undefined;
    var valid: [n]u8 = undefined;
    var image: Tile = undefined;
    var out: Tile = undefined;
    const cam = g.Camera{ .pitch_x = pitch, .pitch_y = pitch };
    const dom = g.Domain{ .width = side, .height = side, .support = plane(g.Mask, &mask), .right = plane(g.Mask, &right), .down = plane(g.Mask, &down) };
    for (&truth, 0..) |*v, i| {
        const u = coord(i % side);
        const w = coord(i / side);
        const back = scene.sheet(u, w);
        v.* = scene.wave(u, w) + if (back) @as(f64, 0.6) else -0.6;
        mask[i] = @intFromBool(squared(u - 0.26) + squared(w - 0.34) > squared(0.085));
        right[i] = @intFromBool(back == scene.sheet(coord(i % side + 1), w));
        down[i] = @intFromBool(back == scene.sheet(u, coord(i / side + 1)));
    }
    const alloc = init.arena.allocator();
    const req = try r.workspaceRequirements(side, side);
    const scratch = std.mem.sliceAsBytes(try alloc.alloc(f64, req.bytes / 8));
    const graph = try g.Operator.init(.G, cam, dom);
    const gauge = try g.Gauge.initInto(graph, null, null, try alloc.alloc(usize, n), try alloc.alloc(g.Component, n));
    if (gauge.components.len != 2) return error.InvalidFixture;
    const count = try g.normalsInto(cam, dom, plane(g.Height, &truth), .{ .x = plane(g.Field, &x), .y = plane(g.Field, &y), .z = plane(g.Field, &z), .valid = plane(g.Validity, &valid) });
    try gauge.project(&truth);
    const opt = r.Options{ .relative_tolerance = 1e-10, .max_iterations = 12000 };
    const Method = enum { round_trip, analytic_normals, light_0, light_90 };
    std.debug.print("{d} valid normals, {d} components\n", .{ count, gauge.components.len });
    for (std.enums.values(Method)) |method| {
        if (method == .analytic_normals) for (0..n) |i| {
            const v = normal(coord(i % side), coord(i / side));
            x[i] = v[0];
            y[i] = v[1];
            z[i] = v[2];
        };
        const info = if (method == .round_trip or method == .analytic_normals)
            try r.integrateInto(cam, dom, .{ .x = plane(g.Height, &x), .y = plane(g.Height, &y), .z = plane(g.Height, &z), .valid = plane(g.Mask, &valid) }, opt, &out, scratch)
        else blk: {
            const k = @sqrt(0.5);
            const light: [3]f64 = if (method == .light_0) .{ k, 0, -k } else .{ 0, k, -k };
            for (&image, 0..) |*v, i| v.* = 0.6 * @max(0, x[i] * light[0] + y[i] * light[1] + z[i] * light[2]);
            break :blk try r.linearInto(cam, dom, .{ .intensity = plane(g.Height, &image), .light = light, .albedo = 0.6 }, opt, &out, scratch);
        };
        if (info.status != .converged or info.components != 2) return error.Unconverged;
        var err: f64 = 0;
        var energy: f64 = 0;
        for (out, truth) |u, v| {
            err += squared(u - v);
            energy += v * v;
        }
        std.debug.print("{s}: R²={d:.8} relative error={e:.4} residual={e:.4} iterations={d}\n", .{ @tagName(method), 1 - err / energy, @sqrt(err / energy), info.relativeResidual(), info.iterations });
    }
}
