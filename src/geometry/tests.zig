const std = @import("std");
const t = std.testing;
const g = @import("../geometry.zig");
const unit = g.Camera{ .pitch_x = 1, .pitch_y = 1 };
const nan = std.math.nan(f64);

fn view(comptime T: type, data: anytype, w: usize, h: usize, stride: usize) T {
    return .{ .data = data, .width = w, .height = h, .stride = stride };
}

fn Frame(comptime n: usize) type {
    return struct {
        x: [n]f64 = @splat(91),
        y: [n]f64 = @splat(92),
        z: [n]f64 = @splat(93),
        valid: [n]u8 = @splat(94),
        fn out(self: *@This(), w: usize, h: usize, stride: usize) g.Normals {
            return .{ .x = view(g.Field, &self.x, w, h, stride), .y = view(g.Field, &self.y, w, h, stride), .z = view(g.Field, &self.z, w, h, stride), .valid = view(g.Validity, &self.valid, w, h, stride) };
        }
        fn normal(self: *const @This(), i: usize) g.Normal {
            return .{ .x = self.x[i], .y = self.y[i], .z = self.z[i] };
        }
    };
}

test "affine ramps recover signed slopes at all boundaries and preserve row padding" {
    const cam = g.Camera{ .pitch_x = 0.75, .pitch_y = 1.25 };
    for ([_]g.Slope{ .{ .x = 1, .y = 0 }, .{ .x = 0, .y = 1 }, .{ .x = -2, .y = 0.5 }, .{ .x = 0, .y = 0 } }) |slope| {
        var z: [13]f64 = @splat(nan);
        for (0..3) |y| for (0..3) |x| {
            z[y * 5 + x] = 3 + cam.pitch_x * slope.x * @as(f64, @floatFromInt(x)) + cam.pitch_y * slope.y * @as(f64, @floatFromInt(y));
        };
        var f = Frame(11){};
        try t.expectEqual(9, try g.normalsInto(cam, .{ .width = 3, .height = 3 }, view(g.Height, &z, 3, 3, 5), f.out(3, 3, 4)));
        for (0..11) |i| {
            if (i % 4 == 3) {
                try t.expectEqual(94, f.valid[i]);
                try t.expectEqual(91, f.x[i]);
                continue;
            }
            const n = f.normal(i);
            try t.expect(n.z < 0 and f.valid[i] == 1);
            try t.expectApproxEqAbs(1, n.x * n.x + n.y * n.y + n.z * n.z, 1e-14);
            const s = try n.slopes(0.001);
            try t.expectApproxEqAbs(slope.x, s.x, 1e-14);
            try t.expectApproxEqAbs(slope.y, s.y, 1e-14);
        }
    }
}

test "a cut rejects cross-sheet slopes, a missing sample need not poison neighbors" {
    var f = Frame(8){};
    const z = [_]f64{ 0, 1, 90, 92, 1, 2, 91, 93 };
    const edges = [_]u8{ 1, 0, 1, 0, 1, 0, 1, 0 };
    var dom = g.Domain{ .width = 4, .height = 2, .right = view(g.Mask, &edges, 4, 2, 4) };
    try t.expectEqual(8, try g.normalsInto(unit, dom, view(g.Height, &z, 4, 2, 4), f.out(4, 2, 4)));
    for (0..8) |i| try t.expectApproxEqAbs(if (i % 4 < 2) @as(f64, 1) else 2, (try f.normal(i).slopes(0)).x, 1e-14);
    dom.support = view(g.Mask, &[_]u8{ 1, 1, 0, 1, 1, 1, 1, 1 }, 4, 2, 4);
    var hole = z;
    hole[2] = nan;
    try t.expectEqual(5, try g.normalsInto(unit, dom, view(g.Height, &hole, 4, 2, 4), f.out(4, 2, 4)));
    try t.expectEqualSlices(u8, &.{ 1, 1, 0, 0, 1, 1, 0, 1 }, &f.valid);
    for ([_]usize{ 2, 3, 6 }) |i| try t.expectEqual(g.Normal{ .x = 0, .y = 0, .z = 0 }, f.normal(i));
}

test "validation rejects malformed inputs before modifying any output" {
    var f = Frame(4){};
    var out = f.out(2, 2, 2);
    const dom = g.Domain{ .width = 2, .height = 2 };
    const z = view(g.Height, &[_]f64{ 0, 0, 0, 0 }, 2, 2, 2);
    try t.expectError(error.NonFinite, g.normalsInto(unit, dom, view(g.Height, &[_]f64{ 0, 0, 0, nan }, 2, 2, 2), out));
    try t.expectError(error.InvalidPitch, g.normalsInto(.{ .pitch_x = 0, .pitch_y = 1 }, dom, z, out));
    try t.expectError(error.InvalidPitch, g.Operator.init(.K, .{ .pitch_x = 1, .pitch_y = nan }, dom));
    try t.expectError(error.Overflow, (g.Domain{ .width = std.math.maxInt(usize), .height = 2 }).validate());
    try t.expectError(error.ShapeMismatch, g.normalsInto(unit, .{ .width = 1, .height = 2 }, z, out));
    try t.expectError(error.OverlappingBuffers, g.normalsInto(unit, dom, view(g.Height, &f.x, 2, 2, 2), out));
    out.z = out.y;
    try t.expectError(error.OverlappingBuffers, g.normalsInto(unit, dom, z, out));
    try t.expectEqualDeep(Frame(4){}, f);
    try t.expectError(error.GrazingNormal, (g.Normal{ .x = 1, .y = 0, .z = -1e-8 }).slopes(1e-4));
    try t.expectError(error.InvalidNormal, (g.Normal{ .x = 0, .y = 0, .z = 1 }).slopes(0));
    var buffer = [_]f64{ 1, 2, 3, 4 };
    const op = try g.Operator.init(.G, unit, dom);
    try t.expectError(error.OverlappingBuffers, op.apply(&buffer, &buffer));
    try t.expectError(error.ShapeMismatch, op.transpose(&buffer, buffer[0..3]));
    try t.expectEqualSlices(f64, &.{ 1, 2, 3, 4 }, &buffer);
}

// Independent tiny dense oracle. Construct edges from coordinates and the
// source masks without invoking Domain adjacency or the production iterator.
const max = 25;
const Matrix = struct {
    a: [3 * max][max]f64 = @splat(@splat(0)),
    count: usize = 0,
    fn add(self: *Matrix, ids: []const usize, weights: []const f64, scale: f64) void {
        for (ids, weights) |i, w| self.a[self.count][i] = w * scale;
        self.count += 1;
    }
};
fn oracle(kind: g.Kind, cam: g.Camera, w: usize, h: usize, mask: []const u8, right: []const u8, down: []const u8) Matrix {
    var m = Matrix{};
    var allowed: [2][max]bool = @splat(@splat(false));
    for (0..w * h) |i| {
        allowed[0][i] = i % w != w - 1 and right[i] != 0 and mask[i] != 0 and mask[i + 1] != 0;
        allowed[1][i] = i / w != h - 1 and down[i] != 0 and mask[i] != 0 and mask[i + w] != 0;
    }
    for (0..w * h) |i| {
        for ([_]usize{ 1, w }, [_]f64{ cam.pitch_x, cam.pitch_y }, 0..) |d, p, j| {
            const ok = allowed[j];
            if (kind == .K) {
                if (ok[i] and ok[i + d]) m.add(&.{ i, i + d, i + 2 * d }, &.{ 1, -2, 1 }, 1 / (p * p));
            } else if (ok[i]) {
                m.add(&.{ i, i + d }, &.{ -1, 1 }, 1 / p);
            } else if (kind == .D and i >= d and ok[i - d]) {
                m.add(&.{ i - d, i }, &.{ -1, 1 }, 1 / p);
            }
        }
        if (kind == .K and allowed[0][i] and allowed[1][i] and allowed[0][i + w] and allowed[1][i + 1])
            m.add(&.{ i, i + 1, i + w, i + w + 1 }, &.{ 1, -1, -1, 1 }, @sqrt(2.0) / (cam.pitch_x * cam.pitch_y));
    }
    return m;
}

fn dot(a: []const f64, b: []const f64) f64 {
    var sum: f64 = 0;
    for (a, b) |x, y| sum += x * y;
    return sum;
}
fn norm(a: []const f64) f64 {
    return @sqrt(dot(a, a));
}

test "D G K match independent dense matrices and satisfy adjoint identities" {
    var prng = std.Random.DefaultPrng.init(0x73ca);
    const rnd = prng.random();
    const cam = g.Camera{ .pitch_x = 0.7, .pitch_y = 1.35 };
    for (0..6) |w| for (0..6) |h| for (0..8) |trial| {
        var mask: [max]u8 = @splat(1);
        var right = mask;
        var down = mask;
        const n = w * h;
        if (trial != 0) for (0..n) |i| {
            mask[i] = @intFromBool(rnd.float(f64) > 0.2);
            right[i] = @intFromBool(rnd.float(f64) > 0.25);
            down[i] = @intFromBool(rnd.float(f64) > 0.25);
        };
        const dom = g.Domain{ .width = w, .height = h, .support = view(g.Mask, &mask, w, h, w), .right = view(g.Mask, &right, w, h, w), .down = view(g.Mask, &down, w, h, w) };
        for (std.enums.values(g.Kind)) |kind| {
            const matrix = oracle(kind, cam, w, h, &mask, &right, &down);
            const op = try g.Operator.init(kind, cam, dom);
            try t.expectEqual(matrix.count, op.rows);
            var a: [max]f64 = undefined;
            var b: [3 * max]f64 = undefined;
            var forward: [3 * max]f64 = undefined;
            var backward: [max]f64 = undefined;
            const x = a[0..n];
            const y = b[0..op.rows];
            const ax = forward[0..op.rows];
            const aty = backward[0..n];
            for (x) |*v| v.* = 2 * rnd.float(f64) - 1;
            for (y) |*v| v.* = 2 * rnd.float(f64) - 1;
            try op.apply(x, ax);
            try op.transpose(y, aty);
            for (ax, 0..) |v, i| try t.expectApproxEqAbs(dot(matrix.a[i][0..n], x), v, 1e-12);
            for (aty, 0..) |v, j| {
                var expected: f64 = 0;
                for (y, 0..) |u, i| expected += u * matrix.a[i][j];
                try t.expectApproxEqAbs(expected, v, 1e-12);
            }
            const scale = @max(1, norm(ax) * norm(y) + norm(x) * norm(aty));
            try t.expect(@abs(dot(ax, y) - dot(x, aty)) / scale < 1e-11);
            @memset(x, 3);
            try op.apply(x, ax);
            for (ax) |v| try t.expectEqual(0, v);
        }
    };
}

test "projection is symmetric, idempotent and leaves anchored islands alone" {
    const mask = [_]u8{ 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1 };
    const dom = g.Domain{ .width = 5, .height = 3, .support = view(g.Mask, &mask, 5, 3, 5) };
    const op = try g.Operator.init(.G, unit, dom);
    var anchors: [15]f64 = @splat(0);
    anchors[8] = 0.01;
    var labels: [15]usize = undefined;
    var groups: [15]g.Component = undefined;
    const gauge = try g.Gauge.initInto(op, null, &anchors, &labels, &groups);
    const h = g.absent;
    try t.expectEqualSlices(usize, &.{ 0, 0, h, 1, 1, 0, 0, h, 1, h, h, h, 2, h, 3 }, gauge.labels);
    try t.expectEqual(4, gauge.components.len);
    try t.expectEqual(4, groups[0].size);
    try t.expect(groups[1].anchored and !groups[0].anchored);
    const x = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    const y = [_]f64{ 2, 1, 1, 0, 3, 7, 5, 2, 1, 0, 5, 4, 8, 0, 1 };
    var px = x;
    var py = y;
    try gauge.project(&px);
    try gauge.project(&py);
    try t.expectEqualSlices(f64, &.{ -3, -2, 0, 4, 5, 2, 3, 0, 9, 0, 0, 0, 0, 0, 0 }, &px);
    try t.expectApproxEqAbs(dot(&px, &y), dot(&x, &py), 1e-12);
    var twice = px;
    try gauge.project(&twice);
    try t.expectEqualSlices(f64, &px, &twice);
    anchors[2] = 1;
    try t.expectError(error.AnchorOutsideSupport, g.Gauge.initInto(op, null, &anchors, &labels, &groups));
}

test "row weights change the active gauge without changing surface topology" {
    const dom = g.Domain{ .width = 4, .height = 1 };
    const op = try g.Operator.init(.D, unit, dom);
    var labels: [4]usize = undefined;
    var groups: [4]g.Component = undefined;
    // The last two D rows share one oriented edge. A missing observation
    // at the last site does not disable its neighbor's derivative.
    const weights = [_]f64{ 0.1, 0, 99, 0 };
    const gauge = try g.Gauge.initInto(op, &weights, null, &labels, &groups);
    try t.expectEqualSlices(usize, &.{ 0, 0, 1, 1 }, gauge.labels);
    var z = [_]f64{ 1, 3, 5, 9 };
    try gauge.project(&z);
    try t.expectEqualSlices(f64, &.{ -1, 1, -2, 2 }, &z);
    const full = try g.Gauge.initInto(op, null, null, &labels, &groups);
    try t.expectEqual(1, full.components.len);
    try t.expectError(error.InvalidWeight, g.Gauge.initInto(op, &.{ 1, -1, 1, 1 }, null, &labels, &groups));
    try t.expectError(error.InvalidWeight, g.Gauge.initInto(op, null, &.{ 0, 0, nan, 0 }, &labels, &groups));
    try t.expectError(error.ShortBuffer, g.Gauge.initInto(op, null, null, labels[0..3], &groups));
    try t.expectError(error.ExpectedFirstDerivative, g.Gauge.initInto(try g.Operator.init(.K, unit, dom), null, null, &labels, &groups));
    var f = Frame(4){};
    try t.expectEqual(0, try g.normalsInto(unit, dom, view(g.Height, &z, 4, 1, 4), f.out(4, 1, 4)));
    try t.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, &f.valid);
}

test "a crease stays connected until explicitly cut" {
    const z = [_]f64{ 1, 0, 1, 1, 0, 1 };
    var f = Frame(6){};
    var labels: [6]usize = undefined;
    var groups: [6]g.Component = undefined;
    var dom = g.Domain{ .width = 3, .height = 2 };
    try t.expectEqual(6, try g.normalsInto(unit, dom, view(g.Height, &z, 3, 2, 3), f.out(3, 2, 3)));
    try t.expect(f.x[0] < 0 and f.x[1] > 0);
    const graph = try g.Operator.init(.G, unit, dom);
    try t.expectEqual(1, (try g.Gauge.initInto(graph, null, null, &labels, &groups)).components.len);
    dom.right = view(g.Mask, &[_]u8{ 1, 0, 1, 1, 0, 1 }, 3, 2, 3);
    const cut = try g.Operator.init(.G, unit, dom);
    try t.expectEqual(2, (try g.Gauge.initInto(cut, null, null, &labels, &groups)).components.len);
    try t.expectEqualSlices(usize, &.{ 0, 0, 1, 0, 0, 1 }, &labels);
    try t.expectEqual(1, (try g.Operator.init(.K, unit, dom)).rows);
}

fn coordinate(i: usize, pitch: f64) f64 {
    return @as(f64, @floatFromInt(i)) * pitch - 0.5;
}
fn sphereError(comptime side: usize) !f64 {
    const pitch = 1.0 / @as(f64, @floatFromInt(side - 1));
    const camera = g.Camera{ .pitch_x = pitch, .pitch_y = pitch };
    const radius = 2;
    var depth: [side * side]f64 = undefined;
    var f = Frame(side * side){};
    for (&depth, 0..) |*v, i| {
        const x = coordinate(i % side, pitch);
        const y = coordinate(i / side, pitch);
        v.* = radius - @sqrt(radius * radius - x * x - y * y);
    }
    try t.expectEqual(depth.len, try g.normalsInto(camera, .{ .width = side, .height = side }, view(g.Height, &depth, side, side, side), f.out(side, side, side)));
    var sum: f64 = 0;
    for (depth, 0..) |z, i| {
        const x = coordinate(i % side, pitch);
        const y = coordinate(i / side, pitch);
        const dx = f.x[i] - x / radius;
        const dy = f.y[i] - y / radius;
        const dz = f.z[i] - (z - radius) / radius;
        sum += dx * dx + dy * dy + dz * dz;
    }
    try t.expect(f.x[0] < 0 and f.y[0] < 0 and f.z[0] < 0);
    try t.expect(f.x[depth.len - 1] > 0 and f.y[depth.len - 1] > 0 and f.z[depth.len - 1] < 0);
    return @sqrt(sum / @as(f64, @floatFromInt(depth.len)));
}
test "front hemisphere normals converge at first order on a fixed patch" {
    const a = try sphereError(17);
    const b = try sphereError(33);
    const c = try sphereError(65);
    for ([_]f64{ a / b, b / c }) |r| try t.expect(r > 1.9 and r < 2.1);
}

test "changing an isolated offset leaves derivatives and curvature unchanged" {
    const right = [_]u8{ 1, 1, 0, 1, 1, 0, 99, 1, 1, 0, 1, 1, 0, 99, 1, 1, 0, 1, 1, 0 };
    const dom = g.Domain{ .width = 6, .height = 3, .right = view(g.Mask, &right, 6, 3, 7) };
    var before: [18]f64 = undefined;
    var after: [18]f64 = undefined;
    for (&before, &after, 0..) |*v, *w, i| {
        v.* = @floatFromInt((i % 6) * (i / 6));
        w.* = v.* + if (i % 6 >= 3) @as(f64, 1000) else 0;
    }
    for (std.enums.values(g.Kind)) |kind| {
        const op = try g.Operator.init(kind, unit, dom);
        var a: [54]f64 = undefined;
        var b: [54]f64 = undefined;
        try op.apply(&before, a[0..op.rows]);
        try op.apply(&after, b[0..op.rows]);
        try t.expectEqualSlices(f64, a[0..op.rows], b[0..op.rows]);
        if (kind == .K) {
            var it = op.iterator();
            var mixed: usize = 0;
            for (a[0..op.rows]) |v| {
                if (it.next().?.term == .xy) {
                    try t.expectApproxEqAbs(std.math.sqrt2, v, 1e-14);
                    mixed += 1;
                } else try t.expectEqual(0, v);
            }
            try t.expectEqual(8, mixed);
        }
    }
}

test "zero width and fully absent rasters are safe" {
    var f = Frame(4){};
    const empty = view(g.Height, &.{}, 0, 2, 7);
    try t.expectEqual(0, empty.row(1).len);
    try t.expectEqual(0, try g.normalsInto(unit, .{ .width = 0, .height = 2 }, empty, f.out(0, 2, 7)));
    const mask = [_]u8{ 0, 0, 0, 0 };
    const dom = g.Domain{ .width = 2, .height = 2, .support = view(g.Mask, &mask, 2, 2, 2) };
    const op = try g.Operator.init(.D, unit, dom);
    var groups: [4]g.Component = undefined;
    var labels: [4]usize = undefined;
    const gauge = try g.Gauge.initInto(op, null, null, &labels, &groups);
    try t.expectEqual(0, gauge.components.len);
    var z = [_]f64{ nan, nan, nan, nan };
    try t.expectEqual(0, try g.normalsInto(unit, dom, view(g.Height, &z, 2, 2, 2), f.out(2, 2, 2)));
    try gauge.project(&z);
    try t.expectEqualSlices(f64, &.{ 0, 0, 0, 0 }, &z);
}
