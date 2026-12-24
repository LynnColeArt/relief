//! Paired single-image experiments on two-dimensional periodic height fields.
const std = @import("std");
const geo = @import("reference/surface.zig");
const Light = @import("reference/light.zig").Light;
const noise = @import("reference/noise.zig");
const spec = @import("spectrum.zig");
const Vector = spec.Vector;
const Complex = spec.Complex;
const Image = spec.Image;
const n = spec.n;
const rho = 0.6;
const anchor = Vector{ .x = 4, .y = 0 };
const probe_height = 0.01;
const read_sd = 0.00125;
const repeats = 100;
const Case = struct {
    probe: Vector,
    height: f64,
    azimuth: u8,
};

fn wave(k: Vector, amplitude: f64, phase: f64) geo.Surface {
    return (geo.Grid{ .width = n, .height = n }).wave(k.x, k.y, amplitude, phase);
}

// Centered binomial blur, implemented in the spatial domain independently
// of the inverse transfer function. Both dimensions wrap at the tile edges.
fn blur(image: *Image) void {
    var tmp: Image = undefined;
    for (0..2) |_| {
        for (image, &tmp) |src, *dest| for (dest, 0..) |*v, x| {
            v.* = 0.25 * (src[(x + n - 1) % n] + 2 * src[x] + src[(x + 1) % n]);
        };
        for (image, 0..) |*row, y| for (row, 0..) |*v, x| {
            v.* = 0.25 * (tmp[(y + n - 1) % n][x] + 2 * tmp[y][x] + tmp[(y + 1) % n][x]);
        };
    }
}

const Frames = struct { mixed: Image, solo: Image };
fn capture(c: Case, light: Light, phases: [2]f64, key: u64, sd: f64) Frames {
    const a = wave(anchor, c.height, phases[0]);
    const b = wave(c.probe, probe_height, phases[1]);
    var frames: Frames = undefined;
    for (0..n) |y| for (0..n) |x| {
        const u: f64 = @floatFromInt(x);
        const v: f64 = @floatFromInt(y);
        const p = a.at(u, v).?;
        const q = b.at(u, v).?;
        frames.mixed[y][x] = light.intensity(.{ .z = p.z + q.z, .dx = p.dx + q.dx, .dy = p.dy + q.dy }, rho);
        frames.solo[y][x] = light.intensity(q, rho);
    };
    blur(&frames.mixed);
    blur(&frames.solo);
    for (0..n) |y| for (0..n / 2) |i| {
        const pair = noise.normalPair(key, y * n / 2 + i);
        for (pair, 0..) |g, j| {
            frames.mixed[y][2 * i + j] += sd * g;
            frames.solo[y][2 * i + j] += sd * g;
        }
    };
    return frames;
}

const joint = @import("joint.zig");
const cancel = @import("cancellation.zig");
const transfer = cancel.transfer;
const estimate = cancel.estimate;

fn hit(z: ?Complex, height: f64, phase: f64) bool {
    const v = z orelse return false;
    const gain = @sqrt(v.re * v.re + v.im * v.im) / height;
    // Dot product with the true unit phasor tests wrapped phase directly.
    return gain >= 0.8 and gain <= 1.2 and v.re * @cos(phase) + v.im * @sin(phase) >= gain * height * @cos(std.math.pi / 12.0);
}

fn contains(peaks: [2]Vector, k: Vector) bool {
    return k.eql(peaks[0]) or k.eql(peaks[1]);
}

const Trial = struct {
    phases: [2]f64,
    known: [2]?Complex,
    solo: ?Complex,
    peaks: [2]Vector,
    searched: [2]?Complex,
    solo_peak: Vector,
    cancelled: cancel.Fit,
    refined: joint.Fit,
};

fn measure(c: Case, light: Light, phases: [2]f64, frames: *const Frames) Trial {
    const s = spec.Spectrum.from(&frames.mixed);
    const solo = spec.Spectrum.from(&frames.solo);
    const peaks = s.strongest();
    const base = cancel.solve(&s, light);
    return .{
        .phases = phases,
        .known = .{ estimate(&s, anchor, light), estimate(&s, c.probe, light) },
        .solo = estimate(&solo, c.probe, light),
        .peaks = peaks,
        .searched = .{ estimate(&s, peaks[0], light), estimate(&s, peaks[1], light) },
        .solo_peak = solo.strongest()[0],
        .cancelled = base,
        .refined = joint.solve(&frames.mixed, &s, light, read_sd, base),
    };
}

const Counts = struct {
    a: usize = 0,
    b: usize = 0,
    both: usize = 0,
    solo: usize = 0,
    lost: usize = 0,
    gained: usize = 0,

    fn add(self: *Counts, a: bool, b: bool, solo: bool) void {
        self.a += @intFromBool(a);
        self.b += @intFromBool(b);
        self.both += @intFromBool(a and b);
        self.solo += @intFromBool(solo);
        self.lost += @intFromBool(solo and !b);
        self.gained += @intFromBool(!solo and b);
    }
};

const Summary = struct {
    known: Counts = .{},
    search: Counts = .{},
    cancel: Counts = .{},
    refined: Counts = .{},
    refined_found: usize = 0,
    sign_decided: usize = 0,
    sign_ambiguous: usize = 0,
    refined_rescued: usize = 0,
    refined_regressed: usize = 0,
    cancel_found: usize = 0,
    cancel_harmonic: usize = 0,
    rescued: usize = 0,
    regressed: usize = 0,
    fallback: usize = 0,
    both_found: usize = 0,
    harmonic: usize = 0,
    fn add(self: *Summary, c: Case, t: Trial) void {
        const a = hit(t.known[0], c.height, t.phases[0]);
        const b = hit(t.known[1], probe_height, t.phases[1]);
        const solo = hit(t.solo, probe_height, t.phases[1]);
        const fa = contains(t.peaks, anchor);
        const fb = contains(t.peaks, c.probe);
        self.known.add(a, b, solo);
        self.search.add(a and fa, b and fb, solo and t.solo_peak.eql(c.probe));
        self.both_found += @intFromBool(fa and fb);
        const harmonic = Vector{ .x = 8, .y = 0 };
        self.harmonic += @intFromBool(!harmonic.eql(c.probe) and contains(t.peaks, harmonic));

        const fit = t.cancelled;
        var ca = false;
        var cb = false;
        for (fit.vectors, fit.coeff) |k, z| {
            if (k.eql(anchor)) ca = hit(z, c.height, t.phases[0]);
            if (k.eql(c.probe)) cb = hit(z, probe_height, t.phases[1]);
        }
        self.cancel.add(ca, cb, solo and t.solo_peak.eql(c.probe));
        self.cancel_found += @intFromBool(contains(fit.vectors, anchor) and contains(fit.vectors, c.probe));
        self.cancel_harmonic += @intFromBool(!harmonic.eql(c.probe) and contains(fit.vectors, harmonic));
        const before = a and fa and b and fb;
        self.rescued += @intFromBool(!before and ca and cb);
        self.regressed += @intFromBool(before and !(ca and cb));
        self.fallback += @intFromBool(!fit.applied);
        const j = t.refined;
        var ja = false;
        var jb = false;
        for (j.vectors, j.coeff) |k, z| {
            if (k.eql(anchor)) ja = hit(z, c.height, t.phases[0]);
            if (k.eql(c.probe)) jb = hit(z, probe_height, t.phases[1]);
        }
        self.refined.add(ja, jb, solo and t.solo_peak.eql(c.probe));
        self.refined_found += @intFromBool(contains(j.vectors, anchor) and contains(j.vectors, c.probe));
        self.sign_decided += @intFromBool(j.status == .dual);
        self.sign_ambiguous += @intFromBool(j.status == .ambiguous);
        self.refined_rescued += @intFromBool(!(ca and cb) and ja and jb);
        self.refined_regressed += @intFromBool(ca and cb and !(ja and jb));
    }
};

test "paired frames cancel common read noise, oblique signed inversion and exact nulls" {
    const light = Light.tilted(45);
    var c = Case{ .probe = .{ .x = -2, .y = 5 }, .height = 0, .azimuth = 45 };
    const phases = [2]f64{ 2.1, -2.5 };
    const same = capture(c, light, phases, 43, read_sd);
    try std.testing.expectEqualDeep(same.mixed, same.solo);
    c.height = 0.01;
    const clean = capture(c, light, phases, 43, 0);
    var s = Summary{};
    s.add(c, measure(c, light, phases, &clean));
    try std.testing.expectEqual(1, s.search.both);
    try std.testing.expectEqual(0, transfer(.{ .x = -5, .y = 5 }, light));
    try std.testing.expectEqual(0, transfer(anchor, Light.tilted(90)));
    try std.testing.expect(!hit(.init(-0.01, 0), 0.01, 0));
}

test "strong orthogonal wave introduces a shading harmonic without a height harmonic" {
    const c = Case{ .probe = .{ .x = 0, .y = 2 }, .height = 0.4, .azimuth = 45 };
    const light = Light.tilted(45);
    const phases = [2]f64{ 0, 0 };
    const frames = capture(c, light, phases, 0, 0);
    var s = Summary{};
    s.add(c, measure(c, light, phases, &frames));
    try std.testing.expectEqual(1, s.harmonic);
    try std.testing.expectEqual(1, s.known.both);
    try std.testing.expectEqual(1, s.search.lost);
    try std.testing.expectEqual(1, s.cancel.both);
    try std.testing.expectEqual(1, s.rescued);
    try std.testing.expectEqual(0, s.cancel_harmonic);
}

const Io = std.Io;
const Writer = Io.Writer;
fn writeCounts(csv: *Writer, c: Case, name: []const u8, counts: Counts, s: Summary) !void {
    try csv.print("{d},{d},{d},{d},{s},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d}\n", .{
        c.azimuth, c.height, c.probe.x, c.probe.y, name, repeats, counts.a, counts.b, counts.both, counts.solo, counts.lost, counts.gained, s.both_found, s.harmonic, s.cancel_found, s.cancel_harmonic, s.rescued, s.regressed, s.fallback, s.refined_found, s.sign_decided, s.sign_ambiguous, s.refined_rescued, s.refined_regressed,
    });
}

const Example = struct {
    index: usize,
    result: Trial,
    image: [2 * n * n]u8,

    fn init(i: usize, c: Case, t: Trial, frame: *const Image) Example {
        var pixels: [n * n]u8 = undefined;
        const scale = if (c.height == 0.01 or c.azimuth == 90) @as(f64, 40) else 3.5;
        for (frame, 0..) |row, y| for (row, 0..) |v, x| {
            pixels[y * n + x] = @intFromFloat(@round(255 * std.math.clamp(0.5 + scale * (v - rho * @sqrt(0.5)), 0, 1)));
        };
        return .{ .index = i, .result = t, .image = std.fmt.bytesToHex(pixels, .lower) };
    }
};

fn cell(c: Case, seed: u32, web: *Writer, csv: *Writer, raw: *Writer) !void {
    const light = Light.tilted(c.azimuth);
    var s = Summary{};
    var first: Example = undefined;
    var loss: ?Example = null;
    for (0..repeats) |i| {
        // Common random numbers across illumination and height settings.
        const bin: u64 = @intCast(17 * c.probe.y + c.probe.x + 8);
        const id = (1 << 48) | (bin << 16) | i;
        const key = noise.key(seed, id, .phase);
        const phases = [2]f64{ 2 * std.math.pi * noise.uniform(key, 0), 2 * std.math.pi * noise.uniform(key, 1) };
        const frames = capture(c, light, phases, noise.key(seed, id, .read), read_sd);
        const t = measure(c, light, phases, &frames);
        s.add(c, t);
        if (i == 0) first = .init(i, c, t, &frames.mixed);
        if (loss == null and s.search.lost > 0) loss = .init(i, c, t, &frames.mixed);
        try std.json.Stringify.value(.{ .condition = c, .trial = i, .result = t }, .{}, raw);
        try raw.writeByte('\n');
    }
    try writeCounts(csv, c, "known", s.known, s);
    try writeCounts(csv, c, "search", s.search, s);
    try writeCounts(csv, c, "cancel", s.cancel, s);
    try writeCounts(csv, c, "refined", s.refined, s);
    try std.json.Stringify.value(.{
        .c = c,
        .s = s,
        .first = first,
        .loss = loss,
        .null_a = transfer(anchor, light) == 0,
        .null_b = transfer(c.probe, light) == 0,
    }, .{}, web);
    try web.writeAll(",\n");
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    const seed = if (args.len == 1) @as(u32, 41) else if (args.len == 3 and std.mem.eql(u8, args[1], "--seed")) try std.fmt.parseInt(u32, args[2], 10) else return error.ExpectedSeed;
    const root = Io.Dir.cwd();
    try root.createDirPath(io, "zig-out/reconstruction");
    const path = try std.fmt.allocPrint(alloc, "zig-out/reconstruction/crossed-{d}", .{Io.Clock.real.now(io).toNanoseconds()});
    try root.createDir(io, path, .default_dir);
    var dir = try root.openDir(io, path, .{});
    defer dir.close(io);
    const manifest = try dir.createFile(io, "manifest.json", .{});
    defer manifest.close(io);
    var buf: [4096]u8 = undefined;
    var info = manifest.writer(io, &buf);
    const builtin = @import("builtin");
    try std.json.Stringify.value(.{
        .schema = 3,
        .suite = "crossed",
        .seed = seed,
        .zig = builtin.zig_version_string,
        .mode = @tagName(builtin.mode),
        .arch = @tagName(builtin.cpu.arch),
        .os = @tagName(builtin.os.tag),
        .tile = n,
        .anchor = anchor,
        .height_b = probe_height,
        .trials_per_cell = repeats,
        .albedo = rho,
        .tilt_deg = 45,
        .read_sd = read_sd,
        .blur = "periodic separable binomial 1,4,6,4,1 over 16",
        .pairing = "common phases and read noise per probe vector and trial across heights and lights",
    }, .{ .whitespace = .indent_2 }, &info.interface);
    try info.interface.flush();
    const report = try dir.createFile(io, "report.html", .{});
    defer report.close(io);
    const summary = try dir.createFile(io, "summary.csv", .{});
    defer summary.close(io);
    const trials = try dir.createFile(io, "trials.jsonl", .{});
    defer trials.close(io);
    var a: [32768]u8 = undefined;
    var b: [8192]u8 = undefined;
    var d: [65536]u8 = undefined;
    var web = report.writer(io, &a);
    var csv = summary.writer(io, &b);
    var raw = trials.writer(io, &d);
    try csv.interface.writeAll("azimuth,height_a,kx_b,ky_b,method,trials,a_hits,b_hits,joint_hits,solo_b_hits,lost_b,gained_b,search_both_found,search_spurious_2a,cancel_both_found,cancel_spurious_2a,joint_rescued,joint_regressed,cancel_fallback,refined_both_found,sign_decided,sign_ambiguous,refined_rescued,refined_regressed\n");
    try web.interface.print("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'><script>const seed={d},cells=[\n", .{seed});
    var count: usize = 0;
    const start = Io.Clock.awake.now(io);
    for ([_]u8{ 90, 0, 30, 45, 75, 85 }) |az| {
        for ([_]f64{ 0.01, 0.2, 0.4 }) |height| {
            for (0..9) |y| for (0..17) |i| {
                const k = Vector{ .x = @as(i32, @intCast(i)) - 8, .y = @intCast(y) };
                if ((y == 0 and k.x <= 0) or k.eql(anchor)) continue;
                try cell(.{ .azimuth = az, .height = height, .probe = k }, seed, &web.interface, &csv.interface, &raw.interface);
                count += 1;
            };
        }
    }
    try web.interface.writeAll("];</script>\n");
    try web.interface.writeAll(@embedFile("crossed.html"));
    try web.interface.flush();
    try csv.interface.flush();
    try raw.interface.flush();
    std.debug.print("{d} paired trials, {d} ms\n{s}/report.html\n", .{ count * repeats, start.durationTo(Io.Clock.awake.now(io)).toMilliseconds(), path });
}

test "at 90 degrees oblique interactions recover either sign without a supplied frequency" {
    const light = Light.tilted(90);
    const c = Case{ .probe = .{ .x = 5, .y = 3 }, .height = 0.4, .azimuth = 90 };
    for ([_]f64{ 0.4, 0.4 + std.math.pi }) |phi| {
        const phases = [2]f64{ phi, -0.93 };
        const frames = capture(c, light, phases, 17, 0);
        const t = measure(c, light, phases, &frames);
        try std.testing.expect(t.refined.status == .dual);
        var summary = Summary{};
        summary.add(c, t);
        try std.testing.expectEqual(1, summary.refined.both);
        try std.testing.expectEqual(0, summary.cancel.both);
        try std.testing.expectApproxEqAbs(c.height * @cos(phi), t.refined.coeff[0].?.re, 1e-6);
        try std.testing.expectApproxEqAbs(c.height * @sin(phi), t.refined.coeff[0].?.im, 1e-6);
    }
}

test "at 90 degrees orthogonal wave gradients leave sign exactly ambiguous" {
    const light = Light.tilted(90);
    const c = Case{ .probe = .{ .x = 0, .y = 5 }, .height = 0.4, .azimuth = 90 };
    const phases = [2]f64{ 0.67, 1.2 };
    const first = capture(c, light, phases, 37, read_sd);
    const opposite = capture(c, light, .{ phases[0] + std.math.pi, phases[1] }, 37, read_sd);
    for (first.mixed, opposite.mixed) |a, b| for (a, b) |u, v| {
        try std.testing.expectApproxEqAbs(u, v, 1e-14);
    };
    const t = measure(c, light, phases, &first);
    try std.testing.expect(t.refined.status == .ambiguous);
    try std.testing.expect(t.refined.coeff[0] == null);
    try std.testing.expect(hit(t.refined.coeff[1], probe_height, phases[1]));
}

test "a stronger mixed bin can lead back to a weak fundamental" {
    const light = Light.tilted(90);
    const c = Case{ .probe = .{ .x = 8, .y = 1 }, .height = 0.4, .azimuth = 90 };
    const phases = [2]f64{ 0.35, 1.7 };
    const frames = capture(c, light, phases, 0, 0);
    const t = measure(c, light, phases, &frames);
    try std.testing.expect(!contains(t.peaks, c.probe));
    var summary = Summary{};
    summary.add(c, t);
    try std.testing.expectEqual(1, summary.refined.both);
}

test "parallel invisible waves are invariant under simultaneous sign reversal" {
    const light = Light.tilted(90);
    const c = Case{ .probe = .{ .x = 3, .y = 0 }, .height = 0.4, .azimuth = 90 };
    const phases = [2]f64{ 0.35, 1.7 };
    const frames = capture(c, light, phases, 51, read_sd);
    const reverse = capture(c, light, .{ phases[0] + std.math.pi, phases[1] + std.math.pi }, 51, read_sd);
    for (frames.mixed, reverse.mixed) |a, b| for (a, b) |u, v| {
        try std.testing.expectApproxEqAbs(u, v, 1e-14);
    };
    const t = measure(c, light, phases, &frames);
    try std.testing.expect(t.refined.status == .fallback and t.refined.coeff[0] == null);
}
