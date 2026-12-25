//! Confidence atlas harness. Truth enters only the renderer and scoring.
const std = @import("std");
const spec = @import("spectrum.zig");
const Light = @import("reference/light.zig").Light;
const periodic = @import("periodic.zig");
const experiment = @import("complexity.zig");
const estimator = @import("confidence.zig");
const K = spec.Vector;
const Config = experiment.Config;
const Draw = experiment.Draw;
const repeats = experiment.repeats;
const sd = experiment.sd;
const Writer = std.Io.Writer;

const Target = struct { k: K, amplitude: f64 };
const targets = [_]Target{
    .{ .k = .{ .x = 4, .y = 0 }, .amplitude = 0.2 },
    .{ .k = .{ .x = 3, .y = 0 }, .amplitude = 0.16 },
    .{ .k = .{ .x = 5, .y = 0 }, .amplitude = 0.24 },
};
const Previous = struct {
    estimate: ?estimator.Estimate,
    hit: bool,
    alternatives: u8,
    weight: f64,
};
const Result = struct {
    audit: ?estimator.Audit = null,
    previous: ?Previous = null,
    estimate: ?estimator.Estimate,
    hit: bool,
    fn probability(self: Result) f64 {
        return if (self.estimate) |e| e.confidence else 0;
    }
};

const Method = enum { single, competing, signed };
fn measure(comptime count: usize, c: Config, target: Target, added: ?K, draw: *const Draw, method: Method) Result {
    var truth = [_]K{ target.k, c.b, experiment.extra, undefined };
    var phases = draw.phase;
    if (added) |k| {
        truth[count - 1] = k;
        phases[count - 1] = draw.phase[3];
    }
    const light = Light.tilted(c.azimuth);
    const image = experiment.capture(count, truth[0..count].*, phases[0..count].*, target.amplitude, c.height(added), light, draw);
    const pair = switch (method) {
        .single => null,
        .competing => estimator.compete(&image, light, sd),
        .signed => estimator.signedComparison(&image, light, sd),
    };
    const prediction = if (pair) |r| r.winner else estimator.estimate(&image, light, sd);
    const hit = if (prediction) |e| e.vector.eql(target.k) and periodic.hit(e.height, target.amplitude, phases[0]) else false;
    return .{ .audit = if (pair) |r| r.audit else null, .estimate = prediction, .hit = hit, .previous = if (pair) |r| .{
        .estimate = r.original,
        .alternatives = r.alternatives,
        .weight = r.weight,
        .hit = if (r.original) |e| e.vector.eql(target.k) and periodic.hit(e.height, target.amplitude, phases[0]) else false,
    } else null };
}

const Trials = [repeats]Result;
const Cell = struct { added: K, trials: Trials };
const Panel = struct {
    method: Method,
    config: Config,
    target: Target,
    baseline: Trials = undefined,
    cells: [78]Cell = undefined,
    len: usize = 0,
    fn run(self: *Panel, draws: *const [repeats]Draw) void {
        const c = self.config;
        for (draws, &self.baseline) |*d, *out| out.* = if (c.before == 2) measure(2, c, self.target, null, d, self.method) else measure(3, c, self.target, null, d, self.method);
        for (1..7) |y| for (0..13) |i| {
            const k = K{ .x = @as(i32, @intCast(i)) - 6, .y = @intCast(y) };
            if (k.eql(c.b) or (c.before == 3 and k.eql(experiment.extra))) continue;
            const cell = &self.cells[self.len];
            self.len += 1;
            cell.added = k;
            for (draws, &cell.trials) |*d, *out| out.* = if (c.before == 2) measure(3, c, self.target, k, d, self.method) else measure(4, c, self.target, k, d, self.method);
        };
    }
};
fn worker(panels: []Panel, draws: *const [repeats]Draw) void {
    for (panels) |*panel| panel.run(draws);
}
fn compute(panels: []Panel, draws: *const [repeats]Draw) !void {
    var threads: [6]std.Thread = undefined;
    var started: usize = 0;
    defer for (threads[0..started]) |thread| thread.join();
    std.debug.assert(panels.len % threads.len == 0);
    const step = panels.len / threads.len;
    for (&threads, 0..) |*thread, i| {
        thread.* = try std.Thread.spawn(.{}, worker, .{ panels[i * step ..][0..step], draws });
        started += 1;
    }
}

fn state(e: ?estimator.Estimate, hit: bool) usize {
    if (e == null or e.?.confidence < 0.9) return 0;
    return if (hit) 2 else 1;
}
const Score = struct {
    uncapped: [3][3]usize = @splat(@splat(0)),
    reversals: usize = 0,
    transitions: [3][3]usize = @splat(@splat(0)),
    hits: usize = 0,
    offered: usize = 0,
    bins: usize = 0,
    orders: usize = 0,
    mean: f64 = 0,
    brier: f64 = 0,
    kept: usize = 0,
    correct: usize = 0,
    // For threshold changes and reliability diagrams in the offline viewer.
    hist: [20][3]f64 = @splat(@splat(0)),
    fn summarize(trials: *const Trials, target: Target, count: usize) Score {
        var s = Score{};
        for (trials) |r| {
            if (r.previous) |old| {
                const i = state(old.estimate, old.hit);
                s.transitions[i][state(r.estimate, r.hit)] += 1;
                const p0 = if (r.audit) |a| a.uncapped else r.probability();
                s.uncapped[i][if (p0 < 0.9) 0 else if (r.hit) @as(usize, 2) else 1] += 1;
                if (r.audit) |a| s.reversals += @intFromBool(a.reversed);
            }
            const p = r.probability();
            const y: f64 = if (r.hit) 1 else 0;
            s.hits += @intFromBool(r.hit);
            s.mean += p / repeats;
            s.brier += (p - y) * (p - y) / repeats;
            if (r.estimate) |e| {
                s.offered += 1;
                s.bins += @intFromBool(e.vector.eql(target.k));
                s.orders += @intFromBool(e.count == count);
            }
            if (p >= 0.9) {
                s.kept += 1;
                s.correct += @intFromBool(r.hit);
            }
            const i = @min(19, @as(usize, @intFromFloat(p * 20)));
            s.hist[i][0] += 1;
            s.hist[i][1] += y;
            s.hist[i][2] += p;
        }
        return s;
    }
};

// Choose the first accepted correction for the signed example, falling
// back to trial one. Only the viewer uses this post-scoring selection.
fn example(trials: *const Trials) usize {
    for (trials, 0..) |r, i| {
        const prev = r.previous orelse continue;
        if (state(prev.estimate, prev.hit) == 1 and state(r.estimate, r.hit) == 2) return i;
    }
    return 0;
}

fn writePanel(p: *const Panel, web: *Writer, csv: *Writer, raw: *Writer) !void {
    const c = p.config;
    const base = Score.summarize(&p.baseline, p.target, c.before);
    try std.json.Stringify.value(.{ .target = p.target, .config = c, .added = @as(?K, null), .trials = &p.baseline }, .{}, raw);
    try raw.writeByte('\n');
    try web.writeAll("{config:");
    try std.json.Stringify.value(c, .{}, web);
    try web.writeAll(",target:");
    try std.json.Stringify.value(p.target, .{}, web);
    try web.writeAll(",base:");
    try std.json.Stringify.value(base, .{}, web);
    try web.writeAll(",cells:[");
    for (p.cells[0..p.len]) |*cell| {
        const s = Score.summarize(&cell.trials, p.target, c.before + 1);
        try std.json.Stringify.value(.{ .config = c, .target = p.target, .added = cell.added, .trials = &cell.trials }, .{}, raw);
        try raw.writeByte('\n');
        try csv.print("{d},{d},{d},{d},{d},{s},{d},{d},{d},", .{ p.target.k.x, p.target.amplitude, c.azimuth, c.b.x, c.before, @tagName(c.budget), cell.added.x, cell.added.y, repeats });
        try csv.print("{d},{d},{d},{d},{d},{d},{d},{d},{d},{d}", .{ base.mean, base.hits, s.mean, s.hits, s.brier, s.kept, s.correct, s.offered, s.bins, s.orders });
        if (p.method != .single) {
            for (s.transitions) |row| for (row) |v| try csv.print(",{d}", .{v});
        }
        if (p.method == .signed) {
            for (s.uncapped) |row| for (row) |v| try csv.print(",{d}", .{v});
            try csv.print(",{d}", .{s.reversals});
        }
        try csv.writeByte('\n');
        const index = if (p.method == .signed) example(&cell.trials) else 0;
        try std.json.Stringify.value(.{ .k = cell.added, .score = s, .sample = cell.trials[index], .index = index }, .{}, web);
        try web.writeByte(',');
    }
    try web.writeAll("]},\n");
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    const last = args[args.len - 1];
    const method: Method = if (std.mem.eql(u8, last, "--signed")) .signed else if (std.mem.eql(u8, last, "--compete")) .competing else .single;
    const competition = method != .single;
    const argc = args.len - @as(usize, @intFromBool(competition));
    const seed = if (argc == 1) @as(u32, 45) else if (argc == 3 and std.mem.eql(u8, args[1], "--seed")) try std.fmt.parseInt(u32, args[2], 10) else return error.ExpectedSeed;
    const draws = try alloc.create([repeats]Draw);
    for (draws, 0..) |*d, i| d.* = Draw.init(seed, i);
    const panels = try alloc.alloc(Panel, 36 * targets.len);
    var index: usize = 0;
    for (targets) |target| for ([_]i32{ 0, 1, 5 }) |bx| for ([_]usize{ 2, 3 }) |before| {
        for ([_]u8{ 90, 85 }) |az| for (std.enums.values(experiment.Budget)) |budget| {
            panels[index] = .{ .method = method, .target = target, .config = .{ .azimuth = az, .b = .{ .x = bx, .y = 3 }, .before = before, .budget = budget }, .cells = undefined, .baseline = undefined };
            index += 1;
        };
    };
    std.debug.assert(index == panels.len);
    const start = std.Io.Clock.awake.now(io);
    try compute(panels, draws);
    const root = std.Io.Dir.cwd();
    try root.createDirPath(io, "zig-out/reconstruction");
    const path = try std.fmt.allocPrint(alloc, "zig-out/reconstruction/{s}-{d}", .{ if (method == .signed) "signed" else if (competition) "competing" else "confidence", std.Io.Clock.real.now(io).toNanoseconds() });
    try root.createDir(io, path, .default_dir);
    var dir = try root.openDir(io, path, .{});
    defer dir.close(io);
    var phases: [repeats][4]f64 = undefined;
    for (draws, &phases) |*draw, *row| row.* = draw.phase;
    const phase_data = try std.json.Stringify.valueAlloc(alloc, phases, .{});
    try dir.writeFile(io, .{ .sub_path = "phases.json", .data = phase_data });
    const report = try dir.createFile(io, "report.html", .{});
    defer report.close(io);
    const table = try dir.createFile(io, "summary.csv", .{});
    defer table.close(io);
    const data = try dir.createFile(io, "trials.jsonl", .{});
    defer data.close(io);
    var a: [16384]u8 = undefined;
    var b: [8192]u8 = undefined;
    var d: [65536]u8 = undefined;
    var web = report.writer(io, &a);
    var csv = table.writer(io, &b);
    var raw = data.writer(io, &d);
    const manifest = .{ .schema = 3, .signed = method == .signed, .competition = competition, .seed = seed, .repeats = repeats, .targets = targets, .extra = experiment.extra, .read_sd = sd, .tile = spec.n, .albedo = 0.6, .tilt = 45, .phase_order = .{ "A", "B", "D", "added" }, .zig = @import("builtin").zig_version_string };
    const meta = try std.json.Stringify.valueAlloc(alloc, manifest, .{});
    try dir.writeFile(io, .{ .sub_path = "manifest.json", .data = meta });
    try web.interface.print("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'><script>const meta={s},phases={s},panels=[\n", .{ meta, phase_data });
    try csv.interface.writeAll("target_x,amplitude,azimuth,bx,waves_before,budget,added_x,added_y,trials,baseline_confidence,baseline_hits,mean_confidence,hits,brier,kept_90,correct_90,offered,target_bin_correct,order_correct");
    if (competition) try csv.interface.writeAll(",low_low,low_miss,low_hit,miss_low,miss_miss,miss_hit,hit_low,hit_miss,hit_hit");
    if (method == .signed) try csv.interface.writeAll(",raw_low_low,raw_low_miss,raw_low_hit,raw_miss_low,raw_miss_miss,raw_miss_hit,raw_hit_low,raw_hit_miss,raw_hit_hit,reversals");
    try csv.interface.writeByte('\n');
    for (panels) |*p| try writePanel(p, &web.interface, &csv.interface, &raw.interface);
    try web.interface.writeAll("];</script>\n");
    try web.interface.writeAll(@embedFile("blind.html"));
    try web.interface.flush();
    try csv.interface.flush();
    try raw.interface.flush();
    std.debug.print("{d} panels in {d} ms\n{s}/report.html\n", .{ panels.len, start.durationTo(std.Io.Clock.awake.now(io)).toMilliseconds(), path });
}

test "a sensor tile alone recovers different frequencies and model orders" {
    var draw = Draw.init(791, 7);
    draw.read = @splat(@splat(0));
    const c = Config{ .before = 2, .b = .{ .x = 0, .y = 3 }, .budget = .add, .azimuth = 90 };
    for (targets) |target| {
        const alone = measure(2, c, target, null, &draw, .single);
        try std.testing.expectApproxEqAbs(0.5, alone.estimate.?.sign, 1e-9);
        try std.testing.expect(alone.probability() <= 0.500001);
        const crossing = measure(3, c, target, .{ .x = 4, .y = 2 }, &draw, .single);
        try std.testing.expect(crossing.hit);
        try std.testing.expect(crossing.probability() > 0.9);
        try std.testing.expectEqual(3, crossing.estimate.?.count);
    }
}

test "non-horizontal tallest mode and sign reversal are discovered from pixel data" {
    const light = Light.tilted(45);
    const k = K{ .x = 2, .y = 3 };
    var draw = Draw.init(111, 7);
    draw.read = @splat(@splat(0));
    for ([_]f64{ 0.7, 0.7 + std.math.pi }) |phi| {
        const image = experiment.capture(2, .{ k, .{ .x = 0, .y = 5 } }, .{ phi, 0.3 }, 0.12, 0.01, light, &draw);
        const e = estimator.estimate(&image, light, sd).?;
        try std.testing.expect(e.vector.eql(k));
        try std.testing.expect(periodic.hit(e.height, 0.12, phi));
    }
}

test "confidence buckets include endpoints and count abstentions" {
    var trials: Trials = @splat(.{ .estimate = null, .hit = false });
    const target = targets[0];
    trials[0] = .{ .estimate = .{ .vector = target.k, .height = .init(0.2, 0), .count = 3, .confidence = 1, .local = 1, .sign = 1, .gap = null, .residual = 0 }, .hit = true };
    const s = Score.summarize(&trials, target, 3);
    try std.testing.expectEqual(99, s.hist[0][0]);
    try std.testing.expectEqual(1, s.hist[19][0]);
    try std.testing.expectEqual(0, s.brier);
    try std.testing.expectEqual(1, s.kept);
}

test "paired outcomes separate corrections from withheld and newly accepted errors" {
    const target = targets[0];
    const e = estimator.Estimate{ .vector = target.k, .height = .init(0.2, 0), .count = 1, .confidence = 0.9, .local = 0.9, .sign = 1, .gap = null, .residual = 1 };
    var trials: Trials = @splat(.{ .estimate = null, .hit = false });
    for (0..3) |i| for (0..3) |j| {
        trials[3 * i + j] = .{ .estimate = if (j == 0) null else e, .hit = j == 2, .previous = .{ .estimate = if (i == 0) null else e, .hit = i == 2, .weight = 1, .alternatives = 0 } };
    };
    const scores = Score.summarize(&trials, target, 1);
    for (scores.transitions) |row| for (row) |v| try std.testing.expectEqual(1, v);
}

test "a faint second harmonic challenges an overconfident companion" {
    const draw = Draw.init(46, 4);
    const c = Config{ .before = 2, .b = .{ .x = 0, .y = 3 }, .budget = .add, .azimuth = 90 };
    const k = K{ .x = -5, .y = 1 };
    const target = targets[1];
    const old = measure(3, c, target, k, &draw, .single);
    const r = measure(3, c, target, k, &draw, .competing);
    try std.testing.expectEqualDeep(old.estimate, r.previous.?.estimate);
    try std.testing.expect(!old.hit and old.probability() > 0.99);
    try std.testing.expect(r.previous.?.alternatives > 0);
    try std.testing.expect(r.estimate.?.vector.eql(target.k));
    try std.testing.expect(r.hit or r.probability() < 0.9);
}

test "visible target passes through Atlas VII without a sign penalty" {
    const draw = Draw.init(46, 2);
    const c = Config{ .azimuth = 85, .before = 2, .budget = .matched, .b = .{ .x = 1, .y = 3 } };
    const result = measure(3, c, targets[0], .{ .x = 4, .y = 4 }, &draw, .signed);
    try std.testing.expect(result.hit and result.audit == null);
    try std.testing.expectEqualDeep(result.previous.?.estimate, result.estimate);
}

test "Atlas VII reverses a high-confidence miss across weak companion sets" {
    const draw = Draw.init(46, 15);
    const c = Config{ .azimuth = 90, .before = 2, .budget = .add, .b = .{ .x = 0, .y = 3 } };
    const r = measure(3, c, targets[0], .{ .x = -6, .y = 1 }, &draw, .signed);
    const old = r.previous.?;
    try std.testing.expectEqual(1, state(old.estimate, old.hit));
    try std.testing.expectEqual(2, state(r.estimate, r.hit));
    try std.testing.expect(r.audit.?.reversed and r.audit.?.supports > 1);
    var trials: Trials = @splat(.{ .estimate = null, .hit = false });
    try std.testing.expectEqual(0, example(&trials));
    trials[15] = r;
    try std.testing.expectEqual(15, example(&trials));
}
