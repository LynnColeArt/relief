//! Stream trial data to disk and embed compact profile coefficients for offline inspection.
const std = @import("std");
const builtin = @import("builtin");
const controls = @import("controls.zig");
const runner = @import("runner.zig");
const Io = std.Io;

const Replay = struct { schema: u8 = 1, source: u64, request: runner.Request };
const Options = struct { suite: runner.Suite = .smoke, seed: u32 = 41, replay: ?[]const u8 = null };

fn options(args: []const [:0]const u8) !Options {
    var o = Options{};
    var i: usize = 1;
    while (i < args.len) : (i += 2) {
        if (i + 1 == args.len) return error.MissingArgument;
        const key = args[i];
        const v = args[i + 1];
        if (std.mem.eql(u8, key, "--suite")) {
            o.suite = std.meta.stringToEnum(runner.Suite, v) orelse return error.InvalidSuite;
        } else if (std.mem.eql(u8, key, "--method")) {
            if (!std.mem.eql(u8, v, "controls")) return error.UnsupportedMethod;
        } else if (std.mem.eql(u8, key, "--seed")) {
            o.seed = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, key, "--replay")) {
            o.replay = v;
        } else return error.UnknownOption;
    }
    if (o.replay != null and args.len != 3) return error.ReplayTakesNoOtherOptions;
    return o;
}

fn revision() u64 {
    var h = std.hash.Wyhash.init(0);
    inline for (.{ "main.zig", "runner.zig", "search.zig", "controls.zig", "reference/surface.zig", "reference/sensor.zig", "reference/light.zig", "reference/noise.zig", "score/profile.zig" }) |path| h.update(@embedFile(path));
    return h.final();
}

fn jsonFile(dir: Io.Dir, io: Io, name: []const u8, value: anytype) !void {
    var buf: [16384]u8 = undefined;
    const f = try dir.createFile(io, name, .{});
    defer f.close(io);
    var stream = f.writer(io, &buf);
    try std.json.Stringify.value(value, .{ .whitespace = .indent_2 }, &stream.interface);
    try stream.interface.flush();
}

const Aggregate = struct {
    success: usize = 0,
    covered: usize = 0,
    gain: f64 = 0,
    phase: f64 = 0,
    phase_count: usize = 0,
    found: usize = 0,
    false_rms: f64 = 0,
    fn add(a: *Aggregate, r: anytype, cycles: u8) void {
        if (r.metrics.resolved) a.success += 1;
        if (r.profile == null) return;
        a.covered += 1;
        a.gain += r.metrics.gain.?;
        if (r.cycles.? == cycles) a.found += 1;
        if (r.metrics.phase_deg) |deg| {
            a.phase += @abs(deg);
            a.phase_count += 1;
        }
        a.false_rms += r.false_relief.?;
    }
    fn mean(a: Aggregate, total: f64) ?f64 {
        return if (a.covered == 0) null else total / @as(f64, @floatFromInt(a.covered));
    }
};

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(alloc);
    const opt = try options(args);
    const reg = try controls.regression();
    const source = revision();
    var grid = runner.Grid.init(opt.suite);
    var seed = opt.seed;
    var first: u8 = 0;
    if (opt.replay) |path| {
        const bytes = try Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(16384));
        const saved = try std.json.parseFromSliceLeaky(Replay, alloc, bytes, .{});
        if (saved.schema != 1 or saved.source != source) return error.ReplayVersionMismatch;
        grid.len = 1;
        grid.repeats = 1;
        grid.cells[0] = saved.request.case;
        first = saved.request.trial;
        seed = saved.request.seed;
    }
    const root = Io.Dir.cwd();
    try root.createDirPath(io, "zig-out/reconstruction");
    const path = try std.fmt.allocPrint(alloc, "zig-out/reconstruction/{s}-{d}", .{ if (opt.replay != null) "replay" else @tagName(opt.suite), Io.Clock.real.now(io).toNanoseconds() });
    try root.createDir(io, path, .default_dir);
    var dir = try root.openDir(io, path, .{});
    defer dir.close(io);
    const suite = if (opt.replay != null) "replay" else @tagName(opt.suite);
    const count = grid.len * grid.repeats;
    const frame = try alloc.alloc(f64, 256 * 256);
    try jsonFile(dir, io, "manifest.json", .{
        .schema = 1,
        .source = source,
        .suite = suite,
        .seed = seed,
        .first_trial = first,
        .repeats = grid.repeats,
        .zig = builtin.zig_version_string,
        .mode = @tagName(builtin.mode),
        .arch = @tagName(builtin.cpu.arch),
        .os = @tagName(builtin.os.tag),
        .track = "integer frequency supplied or searched, unknown phase, linear diffuse orthography",
        .methods = .{ "uncorrected", "compensated", "search" },
        .precision = "f64",
        .units = "unit pixel pitch",
        .albedo = 0.6,
        .tilt_deg = 45,
        .stream = "SplitMix64 keyed by split, sensor, amplitude, cycles, angle, trial and stream v1",
        .sensor = "256x256, 32 subdivisions, noisy adds Gaussian PSF 0.8 px and read SD 0.005. Legacy 256x8 uses centered binomial blur.",
        .cases = grid.cells[0..grid.len],
        .regression = reg,
        .frame_bytes = frame.len * @sizeOf(f64),
    });
    const file = try dir.createFile(io, "trials.jsonl", .{});
    defer file.close(io);
    const summary = try dir.createFile(io, "summary.csv", .{});
    defer summary.close(io);
    const report = try dir.createFile(io, "report.html", .{});
    defer report.close(io);
    var a: [32768]u8 = undefined;
    var b: [8192]u8 = undefined;
    var h: [16384]u8 = undefined;
    var raw = file.writer(io, &a);
    var csv = summary.writer(io, &b);
    var html = report.writer(io, &h);
    const web = &html.interface;
    const writer = &csv.interface;
    try writer.writeAll("method,sensor,cycles,period_px,amplitude,azimuth,success,total,abstained,lower95,upper95,mean_gain,mean_abs_phase_deg,mean_false_rms,frequency_matches,phase_count,status\n");
    try web.writeAll("<!doctype html><meta charset=utf-8><script>const data=");
    try std.json.Stringify.value(.{ .suite = suite, .seed = seed, .first = first, .repeats = grid.repeats, .split = @tagName(grid.cells[0].split), .revision = try std.fmt.allocPrint(alloc, "{d}", .{source}) }, .{}, web);
    try web.writeAll(";const cells=[\n");
    var pass_saved = false;
    var fail_saved = false;
    var completed: usize = 0;
    const start = Io.Clock.awake.now(io);
    for (grid.cells[0..grid.len]) |c| {
        var sample: [256]f64 = undefined;
        var agg = [_]Aggregate{ .{}, .{}, .{} };
        try web.print("{{m:{d},a:{d},angle:{d},sensor:'{s}',trials:[", .{ c.cycles, c.amplitude, c.azimuth, @tagName(c.sensor) });
        for (0..grid.repeats) |i| {
            const req = runner.Request{ .case = c, .seed = seed, .trial = first + @as(u8, @intCast(i)) };
            const tick = Io.Clock.awake.now(io);
            const trial = try runner.run(req, frame);
            if (i == 0) @memcpy(&sample, frame[0..256]);
            const elapsed = tick.durationTo(Io.Clock.awake.now(io)).toNanoseconds();
            try std.json.Stringify.value(.{ .trial = trial, .elapsed_ns = elapsed }, .{}, &raw.interface);
            try raw.interface.writeByte('\n');
            const replay = Replay{ .source = source, .request = req };
            if (completed == 0) try jsonFile(dir, io, "trial.json", replay);
            if (!fail_saved and !trial.results[1].metrics.resolved) {
                try jsonFile(dir, io, "first-miss.json", replay);
                fail_saved = true;
            }
            if (!pass_saved and trial.results[1].metrics.resolved) {
                try jsonFile(dir, io, "first-hit.json", replay);
                pass_saved = true;
            }
            for (&agg, trial.results) |*v, result| v.add(result, c.cycles);
            const coeff = trial.results[0].profile;
            const found = trial.results[2];
            try web.print("[{d:.12},{d:.12},{d:.12},{d},{d:.12},{d:.12}],", .{ trial.phase, if (coeff) |v| v.cos else 0, if (coeff) |v| v.sin else 0, found.cycles orelse 0, if (found.profile) |v| v.cos else 0, if (found.profile) |v| v.sin else 0 });
            completed += 1;
        }
        try web.writeAll("],exposure:");
        try std.json.Stringify.value(sample, .{}, web);
        try web.print(",response:{d:.14},stats:[", .{runner.response(c)});
        for (agg, std.enums.values(runner.Method)) |stats, method| {
            const ci = runner.wilson(stats.success, grid.repeats);
            const status = if (stats.covered == 0) "null_direction" else if (grid.repeats < 100) "diagnostic" else if (stats.success * 10 >= 9 * @as(usize, grid.repeats)) "pass" else "miss";
            try writer.print("{s},{s},{d},{d:.6},{d},{d},{d},{d},{d},{d:.8},{d:.8},", .{ @tagName(method), @tagName(c.sensor), c.cycles, 256 / @as(f64, @floatFromInt(c.cycles)), c.amplitude, c.azimuth, stats.success, grid.repeats, grid.repeats - stats.covered, ci[0], ci[1] });
            const phase = if (stats.phase_count == 0) null else stats.phase / @as(f64, @floatFromInt(stats.phase_count));
            for ([_]?f64{ stats.mean(stats.gain), phase, stats.mean(stats.false_rms) }) |metric| {
                if (metric) |number| try writer.print("{d:.8}", .{number});
                try writer.writeByte(',');
            }
            try writer.print("{d},{d},{s}\n", .{ stats.found, stats.phase_count, status });
            try std.json.Stringify.value(.{ .hits = stats.success, .ci = ci, .gain = stats.mean(stats.gain), .phase = phase, .false_rms = stats.mean(stats.false_rms), .found = stats.found }, .{}, web);
            try web.writeByte(',');
        }
        try web.writeAll("]},\n");
    }
    if (completed != count) return error.IncompleteRun;
    try web.writeAll("];</script>\n");
    try web.writeAll(@embedFile("atlas.html"));
    try web.flush();
    try writer.flush();
    try raw.interface.flush();
    std.debug.print("{d} exposures, {d} methods, {d} ms\n{s}/report.html\n", .{ completed, 3, start.durationTo(Io.Clock.awake.now(io)).toMilliseconds(), path });
}

test {
    _ = controls;
    _ = @import("runner.zig");
    _ = @import("reference/noise.zig");
    _ = @import("score/profile.zig");
}
