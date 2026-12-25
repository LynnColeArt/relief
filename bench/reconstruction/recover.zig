//! Independent analytic surfaces. Only normal or intensity samples and
//! calibration cross into the solver. Truth is used again only for scoring.
const std = @import("std");
const relief = @import("relief");
const g = relief.geometry;
const r = relief.reconstruction;
const geo = @import("reference/surface.zig");
const Light = @import("reference/light.zig").Light;
const noise = @import("reference/noise.zig");
pub const side = 32;
pub const n = side * side;
pub const Tile = [n]f64;
pub const camera = g.Camera{ .pitch_x = 1, .pitch_y = 1 };
pub const domain = g.Domain{ .width = side, .height = side, .periodic = true };
pub const rho = 0.6;
pub const repeats = 12;
const seed = 71;
pub const Scene = enum { long, medium, short, fine, shallow, relief_tile, paint, flat };
const Method = enum { matched, normals, cubic_normals, intensity, cubic_intensity, emboss, flat };
pub const Fixture = struct {
    z: Tile = undefined,
    x: Tile = undefined,
    y: Tile = undefined,
    nz: Tile = undefined,
    image: Tile = undefined,
};
fn cycles(s: Scene) i32 {
    return switch (s) {
        .long => 2,
        .short => 8,
        .fine => 12,
        else => 4,
    };
}
fn phase(trial: usize, k: usize) f64 {
    return 2 * std.math.pi * noise.uniform(noise.key(seed, trial, .phase), k);
}
pub fn fixture(scene: Scene, light: Light, trial: usize) Fixture {
    const grid = geo.Grid{ .width = side, .height = side };
    const large = scene == .relief_tile;
    const waves = [_]geo.Surface{
        grid.wave(cycles(scene), 0, if (large) 0.36 else 0.05, phase(trial, 0)),
        grid.wave(1, 3, if (large) 0.19 else 0.025, phase(trial, 1)),
        grid.wave(-6, 1, if (large) 0.11 else 0.015, phase(trial, 2)),
    };
    const count: usize = if (large or scene == .shallow) 3 else if (scene == .flat) 0 else 1;
    var f = Fixture{};
    for (0..n) |i| {
        var p = geo.Sample{ .z = 0, .dx = 0, .dy = 0 };
        for (waves[0..count]) |w| {
            const q = w.at(@floatFromInt(i % side), @floatFromInt(i / side)).?;
            p.z += q.z;
            p.dx += q.dx;
            p.dy += q.dy;
        }
        f.image[i] = light.intensity(p, rho);
        if (scene == .paint) {
            // The same exposures are attainable on a flat painted twin.
            p = .{ .z = 0, .dx = 0, .dy = 0 };
            const albedo = f.image[i] / light.intensity(p, 1);
            std.debug.assert(albedo >= 0 and albedo <= 1);
            f.image[i] = light.intensity(p, albedo);
        }
        const normal = p.normal();
        f.z[i] = p.z;
        f.x[i] = normal[0];
        f.y[i] = normal[1];
        f.nz[i] = normal[2];
    }
    return f;
}
pub fn view(a: *const Tile) g.Height {
    return .{ .data = a, .stride = side, .width = side, .height = side };
}
fn field(a: *Tile) g.Field {
    return .{ .data = a, .stride = side, .width = side, .height = side };
}
fn matchedNormals(z: *const Tile, scratch: []u8, opt: r.Options, out: *Tile) !r.Summary {
    var x: Tile = undefined;
    var y: Tile = undefined;
    var nz: Tile = undefined;
    var valid: [n]u8 = undefined;
    const count = try g.normalsInto(camera, domain, view(z), .{ .x = field(&x), .y = field(&y), .z = field(&nz), .valid = .{ .data = &valid, .width = side, .height = side, .stride = side } });
    if (count != n) return error.InvalidNormals;
    return r.integrateInto(camera, domain, .{ .x = view(&x), .y = view(&y), .z = view(&nz) }, opt, out, scratch);
}

fn mean(a: *const Tile) f64 {
    var sum: f64 = 0;
    for (a) |v| sum += v;
    return sum / n;
}
fn square(v: f64) f64 {
    return v * v;
}
fn rms(a: *const Tile) f64 {
    const m = mean(a);
    var sum: f64 = 0;
    for (a) |v| sum += square(v - m);
    return @sqrt(sum / n);
}
pub const Score = struct {
    rmse: f64,
    energy: ?f64,
    gain: ?f64,
    phase_deg: ?f64,
    hit: ?bool,
};
pub fn score(scene: Scene, trial: usize, truth: *const Tile, z: *const Tile) Score {
    var error2: f64 = 0;
    var re: f64 = 0;
    var im: f64 = 0;
    const offset = mean(z) - mean(truth);
    for (truth, z, 0..) |v, s, i| {
        const a = 2 * std.math.pi * @as(f64, @floatFromInt(cycles(scene))) * @as(f64, @floatFromInt(i % side)) / side + phase(trial, 0);
        error2 += square(s - offset - v);
        re += (s - offset) * @cos(a);
        im -= (s - offset) * @sin(a);
    }
    const rmse = @sqrt(error2 / n);
    const spread = rms(truth);
    if (spread == 0) return .{ .rmse = rmse, .energy = null, .gain = null, .phase_deg = null, .hit = null };
    const gain = 2 * @sqrt(re * re + im * im) / n / if (scene == .relief_tile) @as(f64, 0.36) else 0.05;
    const degrees = std.math.atan2(im, re) * 180 / std.math.pi;
    return .{ .rmse = rmse, .energy = 1 - square(rmse / spread), .gain = gain, .phase_deg = if (gain < 1e-8) null else degrees, .hit = gain >= 0.8 and gain <= 1.2 and @abs(degrees) <= 15 };
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = init.arena.allocator();
    const req = try r.workspaceRequirements(side, side);
    const scratch = try alloc.alloc(u64, (req.bytes + 7) / 8);
    const dev = fixture(.long, Light.tilted(0), 1000);
    const emboss = rms(&dev.z) / rms(&dev.image);
    const dir = std.Io.Dir.cwd();
    try dir.createDirPath(io, "zig-out");
    const file = try dir.createFile(io, "zig-out/recovery.html", .{});
    defer file.close(io);
    const csv = try dir.createFile(io, "zig-out/recovery.csv", .{});
    defer csv.close(io);
    var buf: [65536]u8 = undefined;
    var tmp: [16384]u8 = undefined;
    var web = file.writer(io, &buf);
    var table = csv.writer(io, &tmp);
    const w = &web.interface;
    const c = &table.interface;
    try c.writeAll("scene,azimuth,trial,method,rmse,energy,gain,phase_deg,hit,status,iterations,relative_residual,absolute_residual\n");
    try w.print("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'><script>const side={d},embossScale={d},samples=[\n", .{ side, emboss });
    const opt = r.Options{ .relative_tolerance = 1e-10, .max_iterations = 4096 };
    for (std.enums.values(Scene)) |scene| for ([_]?u8{ 0, 30, 60, 85, 90, null }) |angle| {
        const az = if (angle) |a| @as(i16, a) else -1;
        const light = if (angle) |a| Light.tilted(a) else Light{ .direction = .{ 0, 0, -1 } };
        const Result = struct { score: Score, abstained: bool };
        var stats: [std.enums.values(Method).len][repeats]Result = undefined;
        for (0..repeats) |trial| {
            const f = fixture(scene, light, trial);
            if (trial == 0) {
                try w.print("{{scene:'{s}',angle:{d},truth:", .{ @tagName(scene), az });
                try std.json.Stringify.value(f.z, .{}, w);
                try w.writeAll(",image:");
                try std.json.Stringify.value(f.image, .{}, w);
                try w.writeAll(",fields:{");
            }
            for (std.enums.values(Method)) |method| {
                var z: Tile = undefined;
                var report: ?r.Summary = null;
                switch (method) {
                    .matched => report = try matchedNormals(&f.z, std.mem.sliceAsBytes(scratch), opt, &z),
                    .normals, .cubic_normals => report = try r.integrateInto(camera, domain, .{ .x = view(&f.x), .y = view(&f.y), .z = view(&f.nz), .stencil = if (method == .normals) .forward else .cubic_periodic }, opt, &z, std.mem.sliceAsBytes(scratch)),
                    .intensity, .cubic_intensity => report = try r.linearInto(camera, domain, .{ .intensity = view(&f.image), .light = light.direction, .albedo = rho, .stencil = if (method == .intensity) .forward else .cubic_periodic }, opt, &z, std.mem.sliceAsBytes(scratch)),
                    .flat => @memset(&z, 0),
                    .emboss => {
                        const dc = mean(&f.image);
                        for (&z, f.image) |*v, u| v.* = emboss * (u - dc);
                    },
                }
                const s = score(scene, trial, &f.z, &z);
                const status = if (report) |v| @tagName(v.status) else "baseline";
                const abstained = if (report) |v| v.status == .no_information else false;
                if (report) |v| if (v.status != .converged and !abstained) return error.Unconverged;
                stats[@intFromEnum(method)][trial] = .{ .score = s, .abstained = abstained };
                try c.print("{s},{d},{d},{s},{d},", .{ @tagName(scene), az, trial, @tagName(method), s.rmse });
                for ([_]?f64{ s.energy, s.gain, s.phase_deg }) |metric| {
                    if (metric) |value| try c.print("{d}", .{value});
                    try c.writeByte(',');
                }
                if (!abstained) if (s.hit) |hit| try c.print("{d}", .{@intFromBool(hit)});
                try c.print(",{s},{d},{d},{d}\n", .{ status, if (report) |v| v.iterations else 0, if (report) |v| v.relativeResidual() else 0, if (report) |v| v.residual else 0 });
                if (trial == 0) {
                    try w.print("{s}:", .{@tagName(method)});
                    try std.json.Stringify.value(z, .{}, w);
                    try w.writeByte(',');
                }
            }
        }
        try w.writeAll("},stats:{");
        for (std.enums.values(Method), stats) |method, trials| {
            try w.print("{s}:", .{@tagName(method)});
            try std.json.Stringify.value(trials, .{}, w);
            try w.writeByte(',');
        }
        try w.writeAll("}},\n");
    };
    try c.flush();
    try w.writeAll("];</script>\n");
    try w.writeAll(@embedFile("recover.html"));
    try w.flush();
    std.debug.print("zig-out/recovery.html and zig-out/recovery.csv\n", .{});
}
