//! Add one wave while holding the target, sensor noise and shared phases
//! fixed. A second arm fixes the total variance of companion heights.
const std = @import("std");
const geo = @import("reference/surface.zig");
const Light = @import("reference/light.zig").Light;
const noise = @import("reference/noise.zig");
const fisher = @import("fisher.zig");
const joint = @import("joint.zig");
const cancel = @import("cancellation.zig");
const periodic = @import("periodic.zig");
const spec = @import("spectrum.zig");
const K = spec.Vector;
const Z = spec.Complex;
const n = spec.n;
const anchor = K{ .x = 4, .y = 0 };
pub const extra = K{ .x = -1, .y = 5 };
const amplitude = 0.2;
pub const sd = 0.00125;
pub const repeats = 100;
pub const Budget = enum { add, matched, slope };
fn norm2(k: K) f64 {
    return @floatFromInt(k.x * k.x + k.y * k.y);
}
pub const Config = struct {
    azimuth: u8,
    b: K,
    before: usize,
    budget: Budget,
    pub fn height(c: Config, added: ?K) f64 {
        const count = c.before + @as(usize, @intFromBool(added != null));
        // Orthogonal Fourier modes add in variance. Differentiation
        // weights each contribution by the squared wave number.
        const sum = norm2(c.b) + (if (c.before == 3) norm2(extra) else 0) + (if (added) |k| norm2(k) else 0);
        return switch (c.budget) {
            .add => 0.01,
            .matched => 0.01 / @sqrt(@as(f64, @floatFromInt(count - 1))),
            .slope => 0.01 * @sqrt(norm2(c.b) / sum),
        };
    }
};

// Use identical draws across all conditions. In a 2→3 contrast the new
// wave must use the same phase as the added wave in the 3→4 contrast.
pub const Draw = struct {
    phase: [4]f64,
    read: spec.Image,
    pub fn init(seed: u32, i: usize) Draw {
        const id = (2 << 48) | i;
        const pk = noise.key(seed, id, .phase);
        const rk = noise.key(seed, id, .read);
        var draw: Draw = undefined;
        for (&draw.phase, 0..) |*p, j| p.* = 2 * std.math.pi * noise.uniform(pk, j);
        for (&draw.read, 0..) |*row, y| for (0..n / 2) |x| {
            const g = noise.normalPair(rk, y * n / 2 + x);
            row[2 * x] = sd * g[0];
            row[2 * x + 1] = sd * g[1];
        };
        return draw;
    }
};

pub fn capture(comptime count: usize, ks: [count]K, phases: [count]f64, target_height: f64, h: f64, light: Light, draw: *const Draw) spec.Image {
    var surfaces: [count]geo.Surface = undefined;
    for (&surfaces, ks, phases, 0..) |*surface, k, p, i| surface.* = periodic.wave(k, if (i == 0) target_height else h, p);
    var frame: spec.Image = undefined;
    for (&frame, 0..) |*row, y| for (row, 0..) |*v, x| {
        var sample = geo.Sample{ .z = 0, .dx = 0, .dy = 0 };
        for (surfaces) |surface| {
            const q = surface.at(@floatFromInt(x), @floatFromInt(y)).?;
            sample.dx += q.dx;
            sample.dy += q.dy;
        }
        v.* = light.intensity(sample, 0.6);
    };
    periodic.blur(&frame);
    for (&frame, draw.read) |*row, r| for (row, r) |*v, g| {
        v.* += g;
    };
    return frame;
}

// Both arms receive the target vector and the model order. The search
// sees no companion vectors, amplitudes, phases, or paired observation.
fn discover(comptime count: usize, s: *const spec.Spectrum) [count]K {
    var ks: [count]K = undefined;
    ks[0] = anchor;
    var power: [count]f64 = @splat(-1);
    for (1..n / 2) |y| for (0..n) |x| {
        if (x == n / 2) continue;
        const z = s.bins[y][x];
        const p = z.re * z.re + z.im * z.im;
        if (p <= power[count - 1]) continue;
        var i = count - 1;
        while (i > 1 and p > power[i - 1]) : (i -= 1) {
            power[i] = power[i - 1];
            if (power[i] >= 0) ks[i] = ks[i - 1];
        }
        power[i] = p;
        ks[i] = .{ .x = if (x < n / 2) @intCast(x) else @as(i32, @intCast(x)) - n, .y = @intCast(y) };
    };
    return ks;
}

const Outcome = struct {
    target: bool = false,
    original: bool = false,
    all: bool = false,
    abstain: bool = true,
    reversed: bool = false,
    estimate: ?Z = null,
};
const Pair = [2]Outcome;
fn infer(comptime count: usize, ks: [count]K, frame: *const spec.Image, s: *const spec.Spectrum, light: Light) [count]?Z {
    const blind = light.direction[0] == 0;
    var seed: @Vector(2 * count, f64) = undefined;
    var interacts = false;
    inline for (ks, 0..) |k, i| {
        if (i > 0 and k.x != 0) interacts = true;
        const initial = if (i == 0 and blind) joint.nullSeed(s, .{ .x = 2 * k.x, .y = 2 * k.y }, light, sd) else cancel.estimate(s, k, light);
        const z = initial orelse return @splat(null);
        seed[2 * i] = z.re;
        seed[2 * i + 1] = z.im;
    }
    const model = joint.Fitter(count).init(ks, light);
    var best = model.fit(frame, seed);
    var abstain = false;
    if (blind) {
        seed[0] = -seed[0];
        seed[1] = -seed[1];
        const other = model.fit(frame, seed);
        abstain = !interacts or @abs(best.sse - other.sse) < 2 * @log(9.0) * sd * sd;
        if (other.sse < best.sse) best = other;
    }
    var out: [count]?Z = undefined;
    inline for (&out, 0..) |*z, i| z.* = .init(best.z[2 * i], best.z[2 * i + 1]);
    if (abstain) out[0] = null;
    return out;
}

fn score(comptime count: usize, ks: [count]K, coeff: [count]?Z, truth: [count]K, phase: [count]f64, h: f64, original: usize) Outcome {
    var out = Outcome{};
    if (coeff[0]) |a| {
        out.estimate = a;
        out.abstain = false;
        out.reversed = a.re * @cos(phase[0]) + a.im * @sin(phase[0]) < 0;
    }
    out.target = periodic.hit(coeff[0], amplitude, phase[0]);
    out.original = out.target;
    out.all = out.target;
    for (truth[1..], 1..) |k, i| {
        var found = false;
        for (ks, coeff) |v, z| if (k.eql(v)) {
            found = periodic.hit(z, h, phase[i]);
            break;
        };
        if (i < original) out.original = out.original and found;
        out.all = out.all and found;
    }
    return out;
}

fn trial(comptime count: usize, c: Config, added: ?K, draw: *const Draw) Pair {
    var truth = [_]K{ anchor, c.b, extra, undefined };
    var phases = draw.phase;
    if (added) |k| {
        truth[count - 1] = k;
        phases[count - 1] = draw.phase[3];
    }
    const ks = truth[0..count].*;
    const phi = phases[0..count].*;
    const light = Light.tilted(c.azimuth);
    const h = c.height(added);
    const frame = capture(count, ks, phi, amplitude, h, light, draw);
    const s = spec.Spectrum.from(&frame);
    const found = discover(count, &s);
    const searched = score(count, found, infer(count, found, &frame, &s, light), ks, phi, h, c.before);
    // A permutation of the same Fourier basis spans exactly the same fit.
    for (found) |k| {
        for (ks) |v| {
            if (k.eql(v)) break;
        } else {
            const known = score(count, ks, infer(count, ks, &frame, &s, light), ks, phi, h, c.before);
            return .{ known, searched };
        }
    }
    return .{ searched, searched };
}

// Design draws have their own fixed phase stream and zero read noise.
// No fitted coefficients or empirical hit counts enter these predictions.
fn predict(comptime count: usize, c: Config, added: ?K) fisher.Summary {
    var truth = [_]K{ anchor, c.b, extra, undefined };
    if (added) |k| truth[count - 1] = k;
    const ks = truth[0..count].*;
    const light = Light.tilted(c.azimuth);
    const h = c.height(added);
    var mean = fisher.Summary{};
    for (0..fisher.samples) |i| {
        var draw = Draw{ .phase = undefined, .read = @splat(@splat(0)) };
        const key = noise.key(fisher.phase_seed, (3 << 48) | i, .phase);
        for (&draw.phase, 0..) |*phi, j| phi.* = 2 * std.math.pi * noise.uniform(key, j);
        if (added != null) draw.phase[count - 1] = draw.phase[3];
        const phases = draw.phase[0..count].*;
        const clean = capture(count, ks, phases, amplitude, h, light, &draw);
        mean.add(fisher.analyze(count, ks, phases, amplitude, h, light, sd, &clean));
    }
    return mean;
}

const Trials = [repeats]Pair;
const Cell = struct { added: K, trials: Trials, prediction: fisher.Summary };
const Panel = struct {
    config: Config,
    baseline: Trials,
    prediction: fisher.Summary = .{},
    cells: [78]Cell,
    len: usize = 0,

    fn run(p: *Panel, draws: *const [repeats]Draw) void {
        const c = p.config;
        p.prediction = if (c.before == 2) predict(2, c, null) else predict(3, c, null);
        for (draws, &p.baseline) |*draw, *out| out.* = if (c.before == 2) trial(2, c, null, draw) else trial(3, c, null, draw);
        for (1..7) |y| for (0..13) |i| {
            const k = K{ .x = @as(i32, @intCast(i)) - 6, .y = @intCast(y) };
            if (k.eql(c.b) or (c.before == 3 and k.eql(extra))) continue;
            const cell = &p.cells[p.len];
            p.len += 1;
            cell.added = k;
            cell.prediction = if (c.before == 2) predict(3, c, k) else predict(4, c, k);
            for (draws, &cell.trials) |*draw, *out| out.* = if (c.before == 2) trial(3, c, k, draw) else trial(4, c, k, draw);
        };
    }
};

const Stats = struct {
    before: usize = 0,
    base_all: usize = 0,
    after: usize = 0,
    gains: usize = 0,
    losses: usize = 0,
    original: usize = 0,
    all: usize = 0,
    abstain: usize = 0,
    reversed: usize = 0,
    fn measure(base: *const Trials, plus: *const Trials, method: usize) Stats {
        var s = Stats{};
        for (base, plus) |x, y| {
            const a = x[method];
            const b = y[method];
            s.before += @intFromBool(a.target);
            s.base_all += @intFromBool(a.all);
            s.after += @intFromBool(b.target);
            s.gains += @intFromBool(!a.target and b.target);
            s.losses += @intFromBool(a.target and !b.target);
            s.original += @intFromBool(b.original);
            s.all += @intFromBool(b.all);
            s.abstain += @intFromBool(b.abstain);
            s.reversed += @intFromBool(b.reversed);
        }
        return s;
    }
    // Two-sided exact McNemar test conditional on the discordant count.
    fn probability(s: Stats) f64 {
        const total = s.gains + s.losses;
        var term: f64 = 1;
        for (0..total) |_| term *= 0.5;
        var sum = term;
        for (0..@min(s.gains, s.losses)) |i| {
            term *= @as(f64, @floatFromInt(total - i)) / @as(f64, @floatFromInt(i + 1));
            sum += term;
        }
        return @min(1, 2 * sum);
    }
};

const Change = struct {
    index: usize,
    before: Outcome,
    after: Outcome,
    fn first(base: *const Trials, plus: *const Trials, method: usize, gain: bool) ?Change {
        for (base, plus, 0..) |x, y, i| {
            if (x[method].target != gain and y[method].target == gain)
                return .{ .index = i, .before = x[method], .after = y[method] };
        }
        return null;
    }
};
const Writer = std.Io.Writer;
fn writePanel(panel: *const Panel, web: *Writer, csv: *Writer, raw: *Writer) !void {
    const c = panel.config;
    try std.json.Stringify.value(.{ .config = c, .added = @as(?K, null), .trials = &panel.baseline }, .{}, raw);
    try raw.writeByte('\n');
    try web.writeAll("{config:");
    try std.json.Stringify.value(c, .{}, web);
    try web.print(",height:{d},baseline:", .{c.height(null)});
    try std.json.Stringify.value(panel.baseline[0], .{}, web);
    try web.writeAll(",prediction:");
    try std.json.Stringify.value(panel.prediction, .{}, web);
    try web.writeAll(",cells:[");
    for (panel.cells[0..panel.len]) |*cell| {
        try std.json.Stringify.value(.{ .config = c, .added = cell.added, .trials = &cell.trials }, .{}, raw);
        try raw.writeByte('\n');
        try web.writeAll("{k:");
        try std.json.Stringify.value(cell.added, .{}, web);
        try web.print(",height:{d},first:", .{c.height(cell.added)});
        try std.json.Stringify.value(cell.trials[0], .{}, web);
        try web.writeAll(",prediction:");
        try std.json.Stringify.value(cell.prediction, .{}, web);
        try web.writeAll(",results:[");
        for ([_][]const u8{ "known", "search" }, 0..) |name, i| {
            const s = Stats.measure(&panel.baseline, &cell.trials, i);
            const p = s.probability();
            try csv.print("{d},{d},{d},{d},{s},{d},{d},{s},", .{ c.azimuth, c.b.x, c.b.y, c.before, @tagName(c.budget), cell.added.x, cell.added.y, name });
            try csv.print("{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{e}", .{ repeats, s.before, s.after, s.gains, s.losses, s.base_all, s.original, s.all, s.abstain, s.reversed, p });
            for ([_]fisher.Summary{ panel.prediction, cell.prediction }) |pred| {
                try csv.print(",{e},{e},{e},{e},{e}", .{ pred.weakest, pred.target, pred.local, pred.distance, pred.forecast });
            }
            try csv.writeByte('\n');
            try std.json.Stringify.value(.{
                .stats = s,
                .p = p,
                .gain = Change.first(&panel.baseline, &cell.trials, i, true),
                .loss = Change.first(&panel.baseline, &cell.trials, i, false),
            }, .{}, web);
            try web.writeByte(',');
        }
        try web.writeAll("]},\n");
    }
    try web.writeAll("]},\n");
}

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

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    const seed = if (args.len == 1) @as(u32, 41) else if (args.len == 3 and std.mem.eql(u8, args[1], "--seed")) try std.fmt.parseInt(u32, args[2], 10) else return error.ExpectedSeed;
    const draws = try alloc.create([repeats]Draw);
    for (draws, 0..) |*d, i| d.* = Draw.init(seed, i);
    const panels = try alloc.alloc(Panel, 36);
    var index: usize = 0;
    for ([_]i32{ 0, 1, 5 }) |bx| for ([_]usize{ 2, 3 }) |before| {
        for ([_]u8{ 90, 85 }) |az| for (std.enums.values(Budget)) |budget| {
            panels[index] = .{ .config = .{ .azimuth = az, .b = .{ .x = bx, .y = 3 }, .before = before, .budget = budget }, .cells = undefined, .baseline = undefined };
            index += 1;
        };
    };
    std.debug.assert(index == panels.len);
    const start = std.Io.Clock.awake.now(io);
    try compute(panels, draws);
    const root = std.Io.Dir.cwd();
    try root.createDirPath(io, "zig-out/reconstruction");
    const path = try std.fmt.allocPrint(alloc, "zig-out/reconstruction/complexity-{d}", .{std.Io.Clock.real.now(io).toNanoseconds()});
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
    const manifest = .{ .schema = 2, .design_seed = fisher.phase_seed, .design_samples = fisher.samples, .seed = seed, .repeats = repeats, .target = anchor, .extra = extra, .height = amplitude, .read_sd = sd, .tile = n, .albedo = 0.6, .tilt = 45, .methods = .{ "known", "search" }, .phase_order = .{ "A", "B", "D", "added" }, .zig = @import("builtin").zig_version_string };
    const meta = try std.json.Stringify.valueAlloc(alloc, manifest, .{});
    try dir.writeFile(io, .{ .sub_path = "manifest.json", .data = meta });
    try web.interface.print("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'><script>const meta={s},phases={s},panels=[\n", .{ meta, phase_data });
    try csv.interface.writeAll("azimuth,bx,by,waves_before,budget,added_x,added_y,method,trials,target_before,target_after,gained,lost,all_before,original_after,all_after,abstained_after,reversed_after,mcnemar_p,min_before,profile_before,local_before,distance_before,forecast_before,min_after,profile_after,local_after,distance_after,forecast_after\n");
    for (panels) |*p| try writePanel(p, &web.interface, &csv.interface, &raw.interface);
    try web.interface.writeAll("];</script>\n");
    try web.interface.writeAll(@embedFile("complexity.html"));
    try web.interface.flush();
    try csv.interface.flush();
    try raw.interface.flush();
    std.debug.print("{d} panels in {d} ms\n{s}/report.html\n", .{ panels.len, start.durationTo(std.Io.Clock.awake.now(io)).toMilliseconds(), path });
}

test "paired discordance probability handles ties and reversals" {
    try std.testing.expectEqual(1, (Stats{}).probability());
    try std.testing.expectEqual(0.03125, (Stats{ .gains = 6 }).probability());
    try std.testing.expectEqual(0.03125, (Stats{ .losses = 6 }).probability());
    try std.testing.expectEqual(0.125, (Stats{ .losses = 6, .gains = 1 }).probability());
}

test "fixed companion height and slope budgets hold across both additions" {
    for ([_]usize{ 2, 3 }) |before| {
        var c = Config{ .before = before, .azimuth = 90, .b = .{ .x = 0, .y = 3 }, .budget = .matched };
        const k = K{ .x = 6, .y = 2 };
        const h = c.height(k);
        try std.testing.expectApproxEqAbs(0.00005, 0.5 * h * h * @as(f64, @floatFromInt(before)), 1e-15);
        c.budget = .slope;
        const original = norm2(c.b) + (if (before == 3) norm2(extra) else 0);
        const a = c.height(null);
        const b = c.height(k);
        try std.testing.expectApproxEqAbs(original * a * a, (original + norm2(k)) * b * b, 1e-15);
    }
}

test "oblique third wave breaks the exact symmetry of an orthogonal pair" {
    const c = Config{ .before = 2, .azimuth = 90, .b = .{ .x = 0, .y = 3 }, .budget = .add };
    var draw = Draw.init(41, 0);
    draw.read = @splat(@splat(0));
    const before = trial(2, c, null, &draw);
    const after = trial(3, c, .{ .x = 5, .y = 2 }, &draw);
    const parallel = trial(3, c, .{ .x = 0, .y = 2 }, &draw);
    for (before, after, parallel) |a, b, d| {
        try std.testing.expect(a.abstain and d.abstain);
        try std.testing.expect(b.all and b.original and b.target);
    }
}

test "four-wave fit tracks both anchor signs with mixed orientations" {
    const c = Config{ .before = 3, .azimuth = 90, .b = .{ .x = 1, .y = 3 }, .budget = .matched };
    var draw = Draw.init(42, 17);
    draw.read = @splat(@splat(0));
    for (0..2) |_| {
        const out = trial(4, c, .{ .x = -5, .y = 4 }, &draw);
        try std.testing.expect(out[0].all);
        try std.testing.expectApproxEqAbs(amplitude * @cos(draw.phase[0]), out[0].estimate.?.re, 1e-6);
        draw.phase[0] += std.math.pi;
    }
}

test "local information can be positive despite exact global ambiguity" {
    const c = Config{ .before = 2, .azimuth = 90, .b = .{ .x = 0, .y = 3 }, .budget = .matched };
    const orthogonal = predict(2, c, null);
    const oblique = predict(3, c, .{ .x = 5, .y = 2 });
    try std.testing.expect(orthogonal.target > 0 and orthogonal.local > 0.99);
    try std.testing.expectApproxEqAbs(0, orthogonal.distance, 1e-9);
    try std.testing.expect(oblique.forecast > 0.9);
    try std.testing.expect(oblique.weakest <= oblique.target);
}
