//! Paired trials. The same continuous renderer and scoring as G2.
const std = @import("std");
const relief = @import("relief");
const r = relief.reconstruction;
const p = r.patches;
const b = @import("recover.zig");
const Light = @import("reference/light.zig").Light;
const Tile = b.Tile;
const n = b.n;
const side = b.side;
const Method = enum { g2, small, medium, large, selected, consensus, damped, hybrid };
const methods = std.enums.values(Method);
const Case = struct { scene: b.Scene, angle: u8 };
const cases = [_]Case{
    .{ .scene = .relief_tile, .angle = 60 }, .{ .scene = .relief_tile, .angle = 0 }, .{ .scene = .relief_tile, .angle = 90 },
    .{ .scene = .shallow, .angle = 60 },     .{ .scene = .long, .angle = 0 },        .{ .scene = .medium, .angle = 0 },
    .{ .scene = .short, .angle = 0 },        .{ .scene = .fine, .angle = 0 },        .{ .scene = .paint, .angle = 0 },
    .{ .scene = .flat, .angle = 0 },
};
const Stats = struct {
    method: Method,
    score: b.Score,
    ghost: f64,
    raw_slope: ?f64,
    integrated_slope: f64,
};
const Trial = struct {
    stats: [methods.len]Stats = undefined,
    counts: [3]usize = @splat(0),
    conflicts: usize = 0,
    ambiguous: usize = 0,
    deficient: usize = 0,
    capped: usize = 0,
    ratio: f64 = 0,
    validation: f64 = 0,
};
const Preview = struct { truth: Tile, image: Tile, fields: [methods.len]Tile };
fn square(x: f64) f64 {
    return x * x;
}
fn float(x: anytype) f64 {
    return @floatFromInt(x);
}
fn ghost(z: *const Tile) f64 {
    var x: f64 = 0;
    var y: f64 = 0;
    for (z, 0..) |v, i| {
        const a = 2 * std.math.pi * (float(i / side) - 2 * float(i % side)) / side;
        x += v * @cos(a);
        y += v * @sin(a);
    }
    return 2 * @sqrt(x * x + y * y) / n;
}
fn shift(i: usize, step: usize, delta: usize) usize {
    const pos = (i / step) % side;
    return i - pos * step + (pos + delta) % side * step;
}
fn derivative(z: *const Tile, i: usize, step: usize) f64 {
    return (-2 * z[shift(i, step, side - 1)] - 3 * z[i] + 6 * z[shift(i, step, 1)] - z[shift(i, step, 2)]) / 6;
}
fn slopeError(f: *const b.Fixture, i: usize, x: f64, y: f64) f64 {
    return square(x + f.x[i] / f.nz[i]) + square(y + f.y[i] / f.nz[i]);
}
const Job = struct {
    case: Case,
    penalty: f64,
    budget: usize,
    trial: usize,
    preview: ?*Preview,
    stats: Trial = .{},
    failure: ?anyerror = null,
    fn start(j: *Job) void {
        j.run() catch |e| {
            j.failure = e;
        };
    }
    fn run(j: *Job) !void {
        const light = Light.tilted(j.case.angle);
        const f = b.fixture(j.case.scene, light, j.trial);
        if (j.preview) |v| {
            v.truth = f.z;
            v.image = f.image;
        }
        var w: p.Workspace = undefined;
        var patches: [n]p.Selection = undefined;
        const im = p.Exposure{ .max_iterations = j.budget, .penalty = j.penalty, .intensity = b.view(&f.image), .light = light.direction, .albedo = b.rho };
        const stats = &j.stats;
        const repeated_rows = std.mem.eql(f64, f.image[0 .. n - side], f.image[side..]);
        for (&patches, 0..) |*patch, i| {
            // Equal rows give identical periodic patch data.
            patch.* = if (i >= side and repeated_rows) patches[i % side] else try p.selectAt(b.camera, b.domain, im, i, &w) orelse return error.NoFit;
            const pair = patch.chosen();
            const a = pair.best();
            stats.counts[patch.index] += 1;
            stats.ambiguous += @intFromBool(pair.ambiguous());
            stats.deficient += @intFromBool(a.rank < 5);
            stats.capped += @intFromBool(a.iterations == j.budget);
            stats.ratio += a.ratio / n;
            stats.validation += a.validation / n;
        }
        const req = comptime r.workspaceRequirements(side, side) catch unreachable;
        var storage: [req.bytes / 8]u64 = undefined;
        const scratch = std.mem.sliceAsBytes(&storage);
        const opt = r.Options{ .relative_tolerance = 1e-10, .max_iterations = 4096 };
        var prior: Tile = undefined;
        for (methods, 0..) |method, k| {
            var z: Tile = undefined;
            var raw: ?f64 = null;
            const report = switch (method) {
                .small, .medium, .large, .selected, .consensus => blk: {
                    var x: Tile = undefined;
                    var y: Tile = undefined;
                    const nz: Tile = @splat(-1);
                    var err: f64 = 0;
                    for (&patches, 0..) |*patch, i| {
                        var s = if (k <= 3) patch.windows[k - 1].?.best().slope else patch.chosen().best().slope;
                        if (method == .consensus) {
                            var vote = p.Consensus.init(s);
                            for ([_]usize{ 1, side }) |step| for ([_]usize{ 1, side - 1 }) |d| {
                                const a = patches[shift(i, step, d)].chosen().best();
                                const offset: f64 = if (d == 1) -1 else 1;
                                vote.add(a.at(if (step == 1) offset else 0, if (step == side) offset else 0));
                            };
                            stats.conflicts += @intFromBool(vote.conflict(0.01));
                            s = vote.result(0.01);
                        }
                        x[i] = s.x;
                        y[i] = s.y;
                        err += slopeError(&f, i, s.x, s.y);
                    }
                    raw = @sqrt(err / n);
                    break :blk try r.integrateInto(b.camera, b.domain, .{
                        .x = b.view(&x),
                        .y = b.view(&y),
                        .z = b.view(&nz),
                        .stencil = .cubic_periodic,
                    }, opt, &z, scratch);
                },
                .g2, .damped, .hybrid => try r.linearInto(b.camera, b.domain, .{
                    .intensity = b.view(&f.image),
                    .light = light.direction,
                    .albedo = b.rho,
                    .stencil = .cubic_periodic,
                    .eta = if (method == .g2) 1e-4 else 0.009,
                    .prior = if (method == .hybrid) &prior else null,
                }, opt, &z, scratch),
            };
            if (report.status != .converged) return error.Unconverged;
            if (method == .consensus) prior = z;
            var err: f64 = 0;
            for (0..n) |i| err += slopeError(&f, i, derivative(&z, i, 1), derivative(&z, i, side));
            stats.stats[k] = .{
                .method = method,
                .score = b.score(j.case.scene, j.trial, &f.z, &z),
                .ghost = ghost(&z),
                .raw_slope = raw,
                .integrated_slope = @sqrt(err / n),
            };
            if (j.preview) |v| v.fields[k] = z;
        }
    }
};
fn batch(jobs: []Job) !void {
    var threads: [6]std.Thread = undefined;
    var count: usize = 0;
    defer for (threads[0..count]) |thread| thread.join();
    for (jobs) |*job| {
        threads[count] = try std.Thread.spawn(.{ .stack_size = 4 * 1024 * 1024 }, Job.start, .{job});
        count += 1;
    }
}
pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const dir = std.Io.Dir.cwd();
    try dir.createDirPath(io, "zig-out");
    const file = try dir.createFile(io, "zig-out/patches.json", .{});
    defer file.close(io);
    var buf: [65536]u8 = undefined;
    var out = file.writer(io, &buf);
    const w = &out.interface;
    try w.writeByte('[');
    const Series = struct { penalty: f64 = 0.009, first: usize = 0, budget: usize = 16, count: usize = cases.len };
    const series = [_]Series{ .{}, .{ .penalty = 0 }, .{ .first = 12, .count = 3 }, .{ .budget = 48, .count = 1 } };
    for (series, 0..) |run, index| for (cases[0..run.count], 0..) |case, k| {
        const penalty = run.penalty;
        var preview: Preview = undefined;
        var jobs: [b.repeats]Job = undefined;
        for (&jobs, 0..) |*j, t| j.* = .{ .case = case, .penalty = penalty, .trial = run.first + t, .budget = run.budget, .preview = if (t == 0) &preview else null };
        try batch(jobs[0..6]);
        try batch(jobs[6..]);
        var stats: [b.repeats]Trial = undefined;
        for (jobs, 0..) |j, t| {
            if (j.failure) |e| return e;
            stats[t] = j.stats;
        }
        if (k != 0 or index != 0) try w.writeByte(',');
        try std.json.Stringify.value(.{ .case = case, .penalty = penalty, .first = run.first, .budget = run.budget, .preview = preview, .trials = stats }, .{}, w);
        try w.writeByte('\n');
        try w.flush();
        std.debug.print("{s} {d} degrees complete\n", .{ @tagName(case.scene), case.angle });
    };
    try w.writeByte(']');
    try w.flush();
    const bytes = try dir.readFileAlloc(io, "zig-out/patches.json", init.arena.allocator(), .limited(16 * 1024 * 1024));
    const html = try dir.createFile(io, "zig-out/patches.html", .{});
    defer html.close(io);
    var web = html.writer(io, &buf);
    try web.interface.writeAll("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><script>const data=");
    try web.interface.writeAll(bytes);
    try web.interface.writeAll(";</script>");
    try web.interface.writeAll(try dir.readFileAlloc(io, "bench/reconstruction/patches.html", init.arena.allocator(), .limited(1024 * 1024)));
    try web.interface.flush();
}
