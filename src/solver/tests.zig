const std = @import("std");
const t = std.testing;
const g = @import("../geometry.zig");
const r = @import("../reconstruction.zig");
const cam = g.Camera{ .pitch_x = 1, .pitch_y = 1 };
const strict = r.Options{ .relative_tolerance = 1e-12, .absolute_tolerance = 1e-14 };
fn view(data: []const f64, w: usize) g.Height {
    return .{ .data = data, .width = w, .height = data.len / w, .stride = w };
}
fn workspace(comptime n: usize) type {
    return [(r.workspaceRequirements(n, 1) catch unreachable).bytes]u8;
}
test "flat measured normals and a frontal light exit before PCG" {
    const dom = g.Domain{ .width = 3, .height = 3 };
    const zero: [9]f64 = @splat(0);
    const z: [9]f64 = @splat(-1);
    var buf: workspace(9) align(8) = undefined;
    var out: [9]f64 = undefined;
    const a = try g.integrateInto(cam, dom, .{ .x = view(&zero, 3), .y = view(&zero, 3), .z = view(&z, 3) }, strict, &out, &buf);
    try t.expect(a.status == .converged and a.iterations == 0);
    try t.expectEqualSlices(f64, &zero, &out);
    const b = try r.linearInto(cam, dom, .{ .intensity = view(&zero, 3), .light = .{ 0, 0, -1 }, .albedo = 1 }, strict, &out, &buf);
    try t.expect(b.status == .no_information and b.iterations == 0);
}

// Independent 3x3 ring. Pin site zero during QR, then subtract the mean
// to express the answer in the same gauge as the iterative solver.
fn ringOracle(dx: [9]f64, dy: [9]f64, weights: [9]f64) [9]f64 {
    const Row = struct { site: usize, i: usize, j: usize };
    const rows = [_]Row{
        .{ .site = 0, .i = 0, .j = 1 }, .{ .site = 1, .i = 1, .j = 2 }, .{ .site = 2, .i = 1, .j = 2 },
        .{ .site = 6, .i = 6, .j = 7 }, .{ .site = 7, .i = 7, .j = 8 }, .{ .site = 8, .i = 7, .j = 8 },
        .{ .site = 0, .i = 0, .j = 3 }, .{ .site = 3, .i = 3, .j = 6 }, .{ .site = 6, .i = 3, .j = 6 },
        .{ .site = 2, .i = 2, .j = 5 }, .{ .site = 5, .i = 5, .j = 8 }, .{ .site = 8, .i = 5, .j = 8 },
    };
    const sites = [_]usize{ 1, 2, 3, 5, 6, 7, 8 };
    var a: [12][8]f64 = @splat(@splat(0));
    for (rows, 0..) |row, i| {
        const scale = @sqrt(weights[row.site]);
        for (sites, 0..) |k, j| {
            if (k == row.i) a[i][j] = -scale;
            if (k == row.j) a[i][j] = scale;
        }
        a[i][7] = scale * (if (i < 6) dx[row.site] else dy[row.site]);
    }
    // Orthogonal Givens rotations on the augmented rectangular matrix.
    for (0..7) |j| for (j + 1..12) |i| {
        const u = a[j][j];
        const v = a[i][j];
        if (v == 0) continue;
        const len = @sqrt(u * u + v * v);
        for (j..8) |k| {
            const b = a[j][k];
            const c = a[i][k];
            a[j][k] = (u * b + v * c) / len;
            a[i][k] = (u * c - v * b) / len;
        }
    };
    var z: [9]f64 = @splat(0);
    var mean: f64 = 0;
    for (0..7) |step| {
        const j = 6 - step;
        var x = a[j][7];
        for (j + 1..7) |k| x -= a[j][k] * z[sites[k]];
        z[sites[j]] = x / a[j][j];
        mean += z[sites[j]] / 8;
    }
    for (&z, 0..) |*v, i| if (i != 4) {
        v.* -= mean;
    };
    return z;
}

test "inconsistent circulation around a hole agrees with independent weighted QR" {
    const mask = [_]u8{ 1, 1, 1, 1, 0, 1, 1, 1, 1 };
    const dom = g.Domain{ .width = 3, .height = 3, .support = .{ .data = &mask, .width = 3, .height = 3, .stride = 3 } };
    const x = [_]f64{ 1, 2, 1, 0, 0, 0, -1, -2, -2 };
    const y = [_]f64{ -1, 0, 1, -2, 0, 1, -1, 0, 2 };
    const z: [9]f64 = @splat(-1);
    const weights = [_]f64{ 1, 0.5, 0.25, 2, 0, 0.9, 0.8, 0.7, 1 };
    var buf: workspace(9) align(8) = undefined;
    var out: [9]f64 = undefined;
    const info = try r.integrateInto(cam, dom, .{ .x = view(&x, 3), .y = view(&y, 3), .z = view(&z, 3), .weights = view(&weights, 3) }, strict, &out, &buf);
    try t.expect(info.status == .converged and info.relativeResidual() < 1e-9);
    const truth = ringOracle(x, y, weights);
    for (out, truth) |u, v| try t.expectApproxEqAbs(v, u, 1e-10);
}

test "cut components retain anchored offsets independently" {
    const right = [_]u8{ 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0 };
    const dom = g.Domain{ .width = 4, .height = 3, .right = .{ .data = &right, .width = 4, .height = 3, .stride = 4 } };
    var x = [_]f64{ 1, 1, -3, -3, 1, 1, -3, -3, 1, 1, -3, -3 };
    const y: [12]f64 = @splat(2);
    const z: [12]f64 = @splat(-1);
    var b: [12]f64 = @splat(0);
    var h = b;
    b[0] = 2;
    h[0] = 37;
    var buf: workspace(12) align(8) = undefined;
    var out: [12]f64 = undefined;
    const input = r.MeasuredNormals{ .x = view(&x, 4), .y = view(&y, 4), .z = view(&z, 4), .anchors = .{ .precision = &b, .height = &h } };
    for ([_]f64{ -3, 8 }) |slope| {
        for (&x, 0..) |*v, i| if (i % 4 >= 2) {
            v.* = slope;
        };
        const info = try r.integrateInto(cam, dom, input, strict, &out, &buf);
        try t.expect(info.status == .converged and info.unanchored == 1 and info.components == 2);
        for (out, 0..) |v, i| {
            const u: f64 = @floatFromInt(i % 4);
            const row: f64 = @floatFromInt(i / 4);
            const expected = if (u < 2) 37 + u + 2 * row else (u - 2.5) * slope + 2 * (row - 1);
            try t.expectApproxEqAbs(expected, v, 1e-9);
        }
    }
}

fn outputField(v: []f64, w: usize) g.Field {
    return .{ .width = w, .height = v.len / w, .stride = w, .data = v };
}
test "G1 to G2 round trip on an open anisotropic grid" {
    const width = 17;
    const n = width * 13;
    const dom = g.Domain{ .width = width, .height = 13 };
    const camera = g.Camera{ .pitch_x = 0.7, .pitch_y = 1.2 };
    var z: [n]f64 = undefined;
    var mean: f64 = 0;
    for (&z, 0..) |*v, i| {
        v.* = 4 + @sin(@as(f64, @floatFromInt(i)) * 0.3) + 0.01 * @as(f64, @floatFromInt(i));
        mean += v.* / n;
    }
    var nx: [n]f64 = undefined;
    var ny: [n]f64 = undefined;
    var nz: [n]f64 = undefined;
    var ok: [n]u8 = undefined;
    const valid = g.Validity{ .width = width, .height = 13, .stride = width, .data = &ok };
    try t.expectEqual(n, try g.normalsInto(camera, dom, view(&z, width), .{ .x = outputField(&nx, width), .y = outputField(&ny, width), .z = outputField(&nz, width), .valid = valid }));
    var buf: workspace(n) align(8) = undefined;
    var out: [n]f64 = undefined;
    const info = try r.integrateInto(camera, dom, .{ .x = view(&nx, width), .y = view(&ny, width), .z = view(&nz, width) }, strict, &out, &buf);
    try t.expect(info.status == .converged and info.relativeResidual() < 1e-9);
    for (out, z) |u, v| try t.expectApproxEqAbs(v - mean, u, 1e-9);
}

test "periodic linear gain matches discrete symbol for mixed and null modes" {
    const side = 16;
    const n = side * side;
    const dom = g.Domain{ .width = side, .height = side, .periodic = true };
    var buf: workspace(n) align(8) = undefined;
    var out: [n]f64 = undefined;
    var z: [n]f64 = undefined;
    var image: [n]f64 = undefined;
    for ([_][2]f64{ .{ 0.36, 0.48 }, .{ 0, 0.6 } }) |a| {
        const wx = @as(f64, 2) * std.math.pi * 3 / side;
        const wy = if (a[0] == 0) @as(f64, 0) else @as(f64, 2) * std.math.pi * 2 / side;
        const re = a[0] * (@cos(wx) - 1) + a[1] * (@cos(wy) - 1);
        const im = a[0] * @sin(wx) + a[1] * @sin(wy);
        const data = re * re + im * im;
        const edges = 4 - 2 * @cos(wx) - 2 * @cos(wy);
        const gain = data / (data + 0.02 * edges + 0.005 * edges * edges);
        for (&z, &image, 0..) |*v, *p, i| {
            const angle = wx * @as(f64, @floatFromInt(i % side)) + wy * @as(f64, @floatFromInt(i / side)) + 0.7;
            v.* = 0.1 * @cos(angle);
            p.* = 0.8 + 0.1 * (re * @cos(angle) - im * @sin(angle));
        }
        const info = try r.linearInto(cam, dom, .{ .intensity = view(&image, side), .light = .{ a[0], a[1], -0.8 }, .albedo = 1, .eta = 0.02, .lambda = 0.005 }, strict, &out, &buf);
        try t.expect(info.status == .converged);
        for (z, out) |u, v| try t.expectApproxEqAbs(gain * u, v, 1e-11);
    }
}

test "zero precision disconnects the weighted graph and reports unused sites" {
    const dom = g.Domain{ .width = 4, .height = 1 };
    const x = [_]f64{ 1, std.math.nan(f64), 2, 0 };
    const z: [4]f64 = @splat(-1);
    const w = [_]f64{ 1, 0, 0, 0 };
    var buf: workspace(4) align(8) = undefined;
    var out: [4]f64 = undefined;
    const info = try r.integrateInto(cam, dom, .{ .x = view(&x, 4), .y = view(&z, 4), .z = view(&z, 4), .weights = view(&w, 4) }, strict, &out, &buf);
    try t.expectEqual(3, info.unanchored);
    try t.expectEqual(2, info.unconstrained);
    try t.expectEqualSlices(f64, &.{ -0.5, 0.5, 0, 0 }, &out);
}

test "solver rejects invalid and overlapping storage, calibration and grazing samples atomically" {
    const dom = g.Domain{ .width = 2, .height = 2 };
    var buf: workspace(4) align(8) = undefined;
    const x: [4]f64 = @splat(1);
    const z: [4]f64 = @splat(-1);
    var out: [4]f64 = @splat(23);
    var input = r.MeasuredNormals{ .x = view(&x, 2), .y = view(&x, 2), .z = view(&z, 2) };
    try t.expectError(error.ShortBuffer, r.integrateInto(cam, dom, input, strict, &out, buf[1..]));
    try t.expectError(error.Overflow, r.workspaceRequirements(std.math.maxInt(usize), 2));
    input.weights = view(&.{ 1, 1, 1, -0.1 }, 2);
    try t.expectError(error.InvalidWeight, r.integrateInto(cam, dom, input, strict, &out, &buf));
    input.weights = null;
    input.min_cosine = 0.8;
    try t.expectError(error.GrazingNormal, r.integrateInto(cam, dom, input, strict, &out, &buf));
    input.x = view(&out, 2);
    try t.expectError(error.OverlappingBuffers, r.integrateInto(cam, dom, input, strict, &out, &buf));
    try t.expectError(error.InvalidCalibration, r.linearInto(cam, dom, .{ .light = .{ 1, 1, -1 }, .albedo = 1, .intensity = view(&x, 2) }, strict, &out, &buf));
    try t.expectError(error.InvalidPenalty, r.linearInto(cam, dom, .{ .light = .{ 0, 0, -1 }, .albedo = 1, .intensity = view(&x, 2), .eta = 0 }, strict, &out, &buf));
    try t.expectEqualSlices(f64, &.{ 23, 23, 23, 23 }, &out);
}

test "tilted reference returns its plane on zero correction and rejects a shadow" {
    const dom = g.Domain{ .width = 3, .height = 2 };
    var buf: workspace(6) align(8) = undefined;
    const img: [6]f64 = @splat(0.6 * (0.1 + 0.8));
    var out: [6]f64 = undefined;
    var input = r.Image{ .light = .{ 0, 0, -1 }, .albedo = 0.6, .ambient = 0.1, .reference = .{ .x = 0.75, .y = 0 }, .intensity = view(&img, 3) };
    const info = try r.linearInto(cam, dom, input, strict, &out, &buf);
    try t.expect(info.status == .converged and info.iterations == 0);
    try t.expectEqualSlices(f64, &.{ 0, 0.75, 1.5, 0, 0.75, 1.5 }, &out);
    input.light = .{ -1, 0, 0 };
    const dark = try r.linearInto(cam, dom, input, strict, &out, &buf);
    try t.expect(dark.status == .no_information);
}

test "an iteration budget is a status, not a successful solve" {
    var buf: workspace(4) align(8) = undefined;
    var out: [4]f64 = undefined;
    const x = [_]f64{ 1, 2, 3, 4 };
    const z: [4]f64 = @splat(-1);
    const info = try r.integrateInto(cam, .{ .width = 2, .height = 2 }, .{ .x = view(&x, 2), .y = view(&z, 2), .z = view(&z, 2) }, .{ .max_iterations = 1 }, &out, &buf);
    try t.expect(info.status == .iteration_limit and info.iterations == 1);
    try t.expect(info.relativeResidual() > 1e-9);
}

test "prior predicts the exposure, unconstrained DC survives and bad input is atomic" {
    const dom = g.Domain{ .width = 3, .height = 3 };
    const prior = [_]f64{ 1, 1.25, 1.5, 1, 1.25, 1.5, 1, 1.25, 1.5 };
    const image: [9]f64 = @splat(0.95);
    var im = r.Image{ .intensity = view(&image, 3), .light = .{ 0.6, 0, -0.8 }, .albedo = 1, .prior = &prior, .eta = 1 };
    var buf: workspace(9) align(8) = undefined;
    var out: [9]f64 = undefined;
    const info = try r.linearInto(cam, dom, im, strict, &out, &buf);
    try t.expectEqual(@as(usize, 0), info.iterations);
    try t.expectEqualSlices(f64, &prior, &out);
    im.prior = prior[0..8];
    try t.expectError(error.ShapeMismatch, r.linearInto(cam, dom, im, strict, &out, &buf));
    im.prior = &out;
    try t.expectError(error.OverlappingBuffers, r.linearInto(cam, dom, im, strict, &out, &buf));
    try t.expectEqualSlices(f64, &prior, &out);
}
