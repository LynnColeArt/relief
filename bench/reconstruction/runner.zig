const std = @import("std");
const geo = @import("reference/surface.zig");
const Light = @import("reference/light.zig").Light;
const sensor = @import("reference/sensor.zig");
const noise = @import("reference/noise.zig");
const score = @import("score/profile.zig");

pub const Suite = enum { smoke, development, resolution, atlas };
pub const Case = struct {
    cycles: u8,
    azimuth: u8,
    amplitude: f64,
    sensor: sensor.Sensor,
    split: enum { smoke, development, evaluation },

    pub fn id(c: Case, trial: u8) u64 {
        return @as(u64, @intFromEnum(c.split)) << 40 | @as(u64, @intFromEnum(c.sensor)) << 32 |
            @as(u64, @intFromBool(c.amplitude == 0.05)) << 24 | @as(u64, c.cycles) << 16 | @as(u64, c.azimuth) << 8 | trial;
    }

    pub fn valid(c: Case) bool {
        return c.cycles > 0 and c.cycles < 128 and c.azimuth <= 90 and (c.amplitude == 0.05 or c.amplitude == 0.01) and
            ((c.split == .smoke) == (c.sensor == .legacy));
    }
};
pub const Request = struct { case: Case, seed: u32, trial: u8 };
pub const Grid = struct {
    cells: [196]Case = undefined,
    len: usize = 0,
    repeats: u8,
    pub fn init(suite: Suite) Grid {
        var g = Grid{ .repeats = switch (suite) {
            .smoke => 1,
            .development => 8,
            else => 100,
        } };
        for ([_]u8{ 85, 64, 32, 16, 8, 4, 2 }) |m| {
            if (suite == .smoke and (m == 85 or m == 2)) continue;
            for ([_]u8{ 0, 30, 60, 75, 85, 89, 90 }) |az| {
                if (suite != .atlas and az != 0 and az != 75 and az != 90) continue;
                for ([_]f64{ 0.01, 0.05 }) |amp| {
                    if (suite == .smoke and amp != 0.05) continue;
                    for ([_]sensor.Sensor{ .legacy, .integrated, .noisy }) |s| {
                        if ((suite == .smoke) != (s == .legacy)) continue;
                        g.cells[g.len] = .{ .cycles = m, .azimuth = az, .amplitude = amp, .sensor = s, .split = switch (suite) {
                            .smoke => .smoke,
                            .development => .development,
                            else => .evaluation,
                        } };
                        g.len += 1;
                    }
                }
            }
        }
        return g;
    }
};

pub const Method = enum { uncorrected, compensated, search };
pub const Coeff = struct { cos: f64, sin: f64 };
const Observation = struct { pixels: []const f64, cycles: u8, light: Light, albedo: f64 };
const Estimate = struct {
    height: sensor.Row,
    slope: sensor.Row,
    fn field(e: *const Estimate) score.Field {
        return .{ .height = &e.height, .slope = &e.slope };
    }
};

/// Project both quadratures. No phase, amplitude, trial ID or truth enters this operation.
fn project(obs: Observation, basis: *const score.Basis) ?Coeff {
    const omega = 2 * std.math.pi * @as(f64, @floatFromInt(obs.cycles)) / sensor.width;
    const sensitivity = obs.albedo * obs.light.direction[0] * omega;
    if (sensitivity == 0) return null;
    var c: f64 = 0;
    var s: f64 = 0;
    for (obs.pixels, 0..) |v, i| {
        c += v * basis.cos[i % sensor.width];
        s += v * basis.sin[i % sensor.width];
    }
    const scale = 2 / (@as(f64, @floatFromInt(obs.pixels.len)) * sensitivity);
    return .{ .cos = -s * scale, .sin = c * scale };
}

pub fn response(c: Case) f64 {
    return opticalResponse(c.cycles, c.sensor);
}

fn opticalResponse(cycles: u8, kind: sensor.Sensor) f64 {
    const w = 2 * std.math.pi * @as(f64, @floatFromInt(cycles)) / sensor.width;
    const aperture = @sin(w / 2) / (w / 2);
    return switch (kind) {
        .legacy => std.math.pow(f64, @cos(w / 2), 4),
        .integrated => aperture,
        .noisy => aperture * @exp(-0.5 * 0.8 * 0.8 * w * w),
    };
}

fn synthesize(coeff: Coeff, cycles: u8, basis: *const score.Basis) Estimate {
    const w = 2 * std.math.pi * @as(f64, @floatFromInt(cycles)) / sensor.width;
    var field: Estimate = undefined;
    for (0..sensor.width) |i| {
        field.height[i] = coeff.cos * basis.cos[i] + coeff.sin * basis.sin[i];
        field.slope[i] = w * (coeff.sin * basis.cos[i] - coeff.cos * basis.sin[i]);
    }
    return field;
}

const Outcome = struct {
    cycles: ?u8 = null,
    profile: ?Coeff,
    metrics: score.Metrics,
    false_relief: ?f64,
};
pub const Trial = struct {
    request: Request,
    phase: f64,
    input_hash: u64,
    truth_hash: u64,
    response: f64,
    results: [3]Outcome,
};

pub fn run(req: Request, buffer: []f64) !Trial {
    const c = req.case;
    if (!c.valid() or req.trial >= 100) return error.InvalidCase;
    const id = c.id(req.trial);
    const phase = if (c.split == .smoke) 0 else 2 * std.math.pi * noise.uniform(noise.key(req.seed, id, .phase), 0);
    const light = Light.tilted(c.azimuth);
    const truth = try sensor.ideal(c.cycles, c.amplitude, phase, light);
    const rows: usize = if (c.sensor == .legacy) 8 else 256;
    if (buffer.len < rows * sensor.width) return error.ShortBuffer;
    const frame = buffer[0 .. rows * sensor.width];
    const surface = (geo.Grid{ .width = sensor.width, .height = rows }).wave(c.cycles, 0, c.amplitude, phase);
    try sensor.capture(surface, light, &truth, c.sensor, noise.key(req.seed, id, .read), frame);
    const basis = score.Basis.init(c.cycles);
    const found = if (light.direction[0] == 0) null else @import("search.zig").dominant(frame);
    const optical_gain = response(c);
    var trial = Trial{ .request = req, .phase = phase, .response = optical_gain, .input_hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(frame)), .truth_hash = std.hash.Wyhash.hash(0, std.mem.asBytes(&truth.height)), .results = undefined };
    const reference = score.Field{ .height = &truth.height, .slope = &truth.slope };
    const flat: sensor.Row = @splat(0);
    for (&trial.results, std.enums.values(Method)) |*out, method| {
        const selected = if (method == .search) found else @as(?u8, c.cycles);
        if (selected == null or light.direction[0] == 0) {
            out.* = .{ .profile = null, .metrics = .{ .eligible = sensor.width }, .false_relief = null };
            continue;
        }
        const k = selected.?;
        const selected_basis = score.Basis.init(k);
        const projection = project(.{ .pixels = frame, .cycles = k, .light = light, .albedo = sensor.albedo }, &selected_basis);
        if (projection) |v| {
            const gain = if (method == .uncorrected) 1 else opticalResponse(k, c.sensor);
            const coeff = Coeff{ .cos = v.cos / gain, .sin = v.sin / gain };
            const pred = synthesize(coeff, k, &selected_basis);
            // Same estimate, two physical explanations of the same verified exposure.
            const twin = try score.measure(&basis, .{ .height = &flat, .slope = &flat }, pred.field(), false);
            out.* = .{ .cycles = k, .profile = coeff, .metrics = try score.measure(&basis, reference, pred.field(), false), .false_relief = twin.rms_height };
        } else {
            out.* = .{ .profile = null, .metrics = .{ .eligible = sensor.width }, .false_relief = null };
        }
    }
    return trial;
}

pub fn wilson(success: usize, total: usize) [2]f64 {
    const z = 1.959963984540054;
    const n: f64 = @floatFromInt(total);
    const p = @as(f64, @floatFromInt(success)) / n;
    const center = p + z * z / (2 * n);
    const half = z * @sqrt((p * (1 - p) + z * z / (4 * n)) / n);
    return .{ @max(0, (center - half) / (1 + z * z / n)), @min(1, (center + half) / (1 + z * z / n)) };
}

test "frozen resolution grid, replay and matched blind controls" {
    const t = std.testing;
    const g = Grid.init(.resolution);
    try t.expectEqual(84, g.len);
    var seen = std.AutoHashMap(u64, void).init(t.allocator);
    defer seen.deinit();
    for (g.cells[0..g.len]) |c| {
        for (0..g.repeats) |i| try seen.putNoClobber(c.id(@intCast(i)), {});
    }
    try t.expectEqual(8400, seen.count());
    try t.expectEqual(196, Grid.init(.atlas).len);
    const buffer = try t.allocator.alloc(f64, 256 * 256);
    defer t.allocator.free(buffer);
    const req = Request{ .case = g.cells[1], .trial = 3, .seed = 41 };
    const a = try run(req, buffer);
    const b = try run(.{ .case = g.cells[1], .trial = 4, .seed = 41 }, buffer);
    try t.expect(a.input_hash != b.input_hash);
    try t.expectEqualDeep(a, try run(req, buffer));
    const smoke = Grid.init(.smoke);
    for (smoke.cells[0..smoke.len]) |c| {
        const trial = try run(.{ .case = c, .seed = 41, .trial = 0 }, buffer);
        const r = trial.results[1];
        if (c.azimuth != 90) try t.expectEqual(c.cycles, trial.results[2].cycles.?);
        if (c.azimuth == 90) {
            try t.expect(r.profile == null and !r.metrics.resolved);
        } else {
            try t.expect(r.metrics.resolved);
            try t.expectApproxEqAbs(r.metrics.gain.? * c.amplitude / @sqrt(2.0), r.false_relief.?, 1e-10);
        }
    }
    try t.expectApproxEqAbs(0.82563, wilson(90, 100)[0], 1e-4);
}
