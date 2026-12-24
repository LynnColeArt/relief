//! Explicit alternatives and nuisance-projected directional evidence.
const std = @import("std");
const dense = @import("dense.zig");
const disjoint = @import("../plane.zig").disjoint;
pub const Choice = struct {
    preview: usize,
    near: usize,
    spread: f64,
    ambiguous: bool,
    complete: bool,
};
pub const Candidate = struct { light: dense.Light, start: ?[]const f64 = null };
pub fn bank() [25]Candidate {
    var out: [25]Candidate = undefined;
    out[0] = .{ .light = .{ 0, 0, -1 } };
    for ([_]f64{ 30, 45, 60 }, 0..) |deg, i| {
        const tilt = deg * std.math.pi / 180;
        const a = @sin(tilt);
        const z = -@cos(tilt);
        for (0..4) |j| {
            const theta = @as(f64, @floatFromInt(j)) * std.math.pi / 4;
            const x = if (j == 2) 0 else a * @cos(theta);
            const y = a * @sin(theta);
            out[1 + 8 * i + j] = .{ .light = .{ x, y, z } };
            out[5 + 8 * i + j] = .{ .light = .{ -x, -y, z } };
        }
    }
    return out;
}
/// The stable minimum objective is a display convention. Data-cost
/// tolerance (summed pseudo-Huber units) determines the competing set.
/// All buffers must be mutually disjoint and disjoint from solver and inputs.
pub fn compare(s: *dense.Solver, input: dense.Input, opt: dense.Options, candidates: []const Candidate, tolerance: f64, reports: []dense.Report, fields: []f64) !Choice {
    const n = s.grid.domain.width * s.grid.domain.height;
    if (candidates.len == 0 or candidates.len != reports.len or fields.len != try std.math.mul(usize, n, reports.len)) return error.ShapeMismatch;
    if (!(tolerance >= 0 and std.math.isFinite(tolerance))) return error.InvalidTolerance;
    inline for (.{ reports, fields }) |dst| {
        try disjoint(dst, s.storage);
        try disjoint(dst, input.image);
        try disjoint(dst, input.psf);
        try disjoint(dst, candidates);
        try s.grid.domain.checkOutput(dst);
        if (input.valid) |v| try disjoint(dst, v);
        if (input.noise) |v| try disjoint(dst, v);
        if (input.model.reflectance) |v| try disjoint(dst, v);
        if (input.anchors) |a| {
            try disjoint(dst, a.precision);
            try disjoint(dst, a.height);
        }
        for (candidates) |c| if (c.start) |z| try disjoint(dst, z);
    }
    try disjoint(fields, reports);
    var choice = Choice{ .preview = 0, .near = 0, .spread = 0, .ambiguous = false, .complete = true };
    var best: f64 = std.math.inf(f64);
    for (candidates, reports, 0..) |c, *r, i| {
        var im = input;
        im.model.light = c.light;
        r.* = try s.solve(im, opt, c.start);
        if (r.status != .converged) choice.complete = false;
        @memcpy(fields[i * n ..][0..n], s.heights());
        if (r.cost.total() < best) {
            best = r.cost.total();
            choice.preview = i;
        }
    }
    const winner = reports[choice.preview];
    if (winner.covered == 0) choice.ambiguous = true;
    for (reports) |r| if (r.cost.data <= winner.cost.data + tolerance) {
        choice.near += 1;
    };
    // Componentwise signed slope ranges over all data-compatible fits.
    for (0..n) |i| {
        var lo: [2]f64 = @splat(std.math.inf(f64));
        var hi: [2]f64 = @splat(-std.math.inf(f64));
        for (reports, 0..) |r, j| {
            if (r.cost.data > winner.cost.data + tolerance) continue;
            const normal = (s.grid.sample(input.model, fields[j * n ..][0..n], i) orelse continue).normal;
            const slope = if (input.model.pinhole) |cam| try cam.ray(@floatFromInt(i % s.grid.domain.width), @floatFromInt(i / s.grid.domain.width)).gradient(normal) else try normal.slopes(0);
            for ([_]f64{ slope.x, slope.y }, 0..) |v, k| {
                lo[k] = @min(lo[k], v);
                hi[k] = @max(hi[k], v);
            }
        }
        for (lo, hi) |a, b| {
            choice.spread = @max(choice.spread, b - a);
            if (a < -1e-6 and b > 1e-6) choice.ambiguous = true;
        }
    }
    return choice;
}
fn dot(a: []const f64, b: []const f64) f64 {
    var sum: f64 = 0;
    for (a, b) |x, y| sum += x * y;
    return sum;
}
fn remove(v: []f64, q: []const f64) void {
    const a = dot(v, q);
    for (v, q) |*x, y| x.* -= a * y;
}
/// Input is whitened. Overwrite columns with an orthonormal basis and
/// detail with the orthogonal residual. No pixel-square projector.
pub fn sensitivity(detail: []f64, columns: []f64) !f64 {
    const n = detail.len;
    if (n == 0 or columns.len % n != 0) return error.ShapeMismatch;
    try disjoint(detail, columns);
    for (columns) |v| if (!std.math.isFinite(v)) return error.NonFinite;
    var count: usize = 0;
    for (0..columns.len / n) |i| {
        const v = columns[i * n ..][0..n];
        const initial = dot(v, v);
        for (0..2) |_| for (0..count) |j| remove(v, columns[j * n ..][0..n]);
        const norm = @sqrt(dot(v, v));
        if (norm <= 1e-10 * @sqrt(initial)) continue;
        for (v) |*x| x.* /= norm;
        remove(detail, v);
        if (i != count) @memcpy(columns[count * n ..][0..n], v);
        count += 1;
    }
    const norm = @sqrt(dot(detail, detail));
    if (!std.math.isFinite(norm)) return error.NonFinite;
    return norm;
}

test "opposite frontal starts, exact reversal bank and unrestricted paint" {
    const t = std.testing;
    const lights = bank();
    for (0..3) |i| for (0..4) |j| {
        const a = lights[1 + 8 * i + j].light;
        const b = lights[5 + 8 * i + j].light;
        try t.expect(a[0] == -b[0] and a[1] == -b[1] and a[2] == b[2]);
    };
    var mem: [try dense.workspaceBytes(16)]u8 align(8) = undefined;
    var solver = try dense.Solver.init(.{ .domain = .{ .width = 4, .height = 4 }, .cam = .{ .pitch_x = 1, .pitch_y = 1 } }, &mem);
    const pos = [_]f64{ 0, 0.25, 0.25, 0, 0, 0.25, 0.25, 0, 0, 0.25, 0.25, 0, 0, 0.25, 0.25, 0 };
    var neg: [16]f64 = undefined;
    for (pos, &neg) |v, *w| w.* = -v;
    const im = dense.Input{ .model = .{ .light = .{ 0, 0, -1 } }, .image = &@as([16]f64, @splat(0.95)) };
    var reports: [2]dense.Report = undefined;
    var fields: [32]f64 = undefined;
    const choice = try compare(&solver, im, .{}, &.{ .{ .light = im.model.light, .start = &pos }, .{ .light = im.model.light, .start = &neg } }, 1e-10, &reports, &fields);
    try t.expect(choice.ambiguous and choice.near == 2 and choice.preview == 0);
    try t.expectEqual(reports[0].cost.data, reports[1].cost.data);
    var v = [_]f64{ 1, 2, 3 };
    var paint = [_]f64{ 1, 0, 0, 0, 2, 0, 0, 0, 0.3 };
    try t.expectApproxEqAbs(@as(f64, 0), try sensitivity(&v, &paint), 1e-12);
}

/// Opposite physical paraboloids. The gradient at a far corner has
/// magnitude 0.05. solve() projects away the arbitrary constant.
pub fn frontalStarts(grid: dense.Grid, positive: []f64, negative: []f64) !void {
    const n = try grid.domain.validate();
    try grid.cam.validate();
    if (n == 0 or positive.len != n or negative.len != n) return error.ShapeMismatch;
    try @import("../plane.zig").disjoint(positive, negative);
    try grid.domain.checkOutput(positive);
    try grid.domain.checkOutput(negative);
    const w = grid.domain.width;
    const cx = 0.5 * @as(f64, @floatFromInt(w - 1)) * grid.cam.pitch_x;
    const cy = 0.5 * @as(f64, @floatFromInt(grid.domain.height - 1)) * grid.cam.pitch_y;
    const radius = @sqrt(cx * cx + cy * cy);
    if (!(radius > 0 and std.math.isFinite(radius))) return error.InvalidPitch;
    for (positive, negative, 0..) |*p, *q, i| {
        const x = @as(f64, @floatFromInt(i % w)) * grid.cam.pitch_x - cx;
        const y = @as(f64, @floatFromInt(i / w)) * grid.cam.pitch_y - cy;
        p.* = 0.025 * ((x * x + y * y) / radius);
        q.* = -p.*;
    }
}

test "bank retains a reversed twin when the preferred orientation is wrong" {
    const t = std.testing;
    const n = 16;
    var mem: [try dense.workspaceBytes(n)]u8 align(8) = undefined;
    var s = try dense.Solver.init(.{ .domain = .{ .width = 4, .height = 4 }, .cam = .{ .pitch_x = 1, .pitch_y = 1 } }, &mem);
    var plus: [n]f64 = undefined;
    var minus: [n]f64 = undefined;
    try frontalStarts(s.grid, &plus, &minus);
    for (plus, minus) |p, q| try t.expect(p == -q);
    const image = [_]f64{ 0.62, 0.74, 0.81, 0.67, 0.62, 0.74, 0.81, 0.67, 0.62, 0.74, 0.81, 0.67, 0.62, 0.74, 0.81, 0.67 };
    const candidates = bank();
    var reports: [25]dense.Report = undefined;
    var fields: [25 * n]f64 = undefined;
    const choice = try compare(&s, .{ .image = &image, .model = .{ .light = .{ 0, 0, -1 } } }, .{ .outer = 6 }, &candidates, 1e-8, &reports, &fields);
    try t.expect(choice.ambiguous and choice.near >= 2);
    for (fields[9 * n .. 10 * n], fields[13 * n .. 14 * n]) |p, q| try t.expectApproxEqAbs(p, -q, 1e-10);
}
