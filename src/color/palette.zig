//! Palette compilation. See data/README.md for provenance and redistribution notices.
const std = @import("std");
const color = @import("../color.zig");
const Rgb = [3]u8;
const Vec = @Vector(3, f64);

pub const Preset = enum { inlet, grayscale, turbo, jet, spectral, viridis, magma, inferno, plasma };
pub const Space = enum { srgb, linear_rgb, oklab };
pub const Stop = struct { position: f64, rgb: Rgb };

fn table(comptime file: []const u8) []const Rgb {
    const bytes = @embedFile("data/" ++ file ++ ".rgb");
    return std.mem.bytesAsSlice(Rgb, bytes[0..bytes.len]);
}

fn anchors(preset: Preset) []const Rgb {
    return switch (preset) {
        .inlet => &.{ .{ 255, 0, 0 }, .{ 204, 128, 61 }, .{ 128, 255, 128 }, .{ 64, 102, 191 }, .{ 0, 0, 255 } },
        .grayscale => &.{ .{ 0, 0, 0 }, .{ 255, 255, 255 } },
        .turbo => table("turbo"),
        .spectral => table("spectral"),
        .viridis => table("viridis"),
        .magma => table("magma"),
        .inferno => table("inferno"),
        .plasma => table("plasma"),
        .jet => unreachable, // Analytic ramp.
    };
}

pub const Palette = struct {
    const last = 4095;
    table: [last + 1]Rgb,

    pub fn init(preset: Preset) Palette {
        var palette: Palette = undefined;
        if (preset == .jet) {
            for (&palette.table, 0..) |*rgb, i| {
                const phase = 4 * unit(i);
                for (rgb, [_]f64{ 3, 2, 1 }) |*c, center| c.* = byte(1.5 - @abs(phase - center));
            }
            return palette;
        }
        const stops = anchors(preset);
        for (&palette.table, 0..) |*rgb, i| {
            const scaled = i * (stops.len - 1);
            const k = @min(scaled / last, stops.len - 2);
            const w = scaled - k * last;
            for (rgb, stops[k], stops[k + 1]) |*channel, a, b| {
                channel.* = @intCast((a * (last - w) + b * w + last / 2) / last);
            }
        }
        return palette;
    }

    /// Compile borrowed stops once. No references to the input survive.
    pub fn custom(stops: []const Stop, space: Space) !Palette {
        if (stops.len < 2 or stops[0].position != 0 or stops[stops.len - 1].position != 1)
            return error.InvalidStops;
        for (stops[1..], stops[0 .. stops.len - 1]) |curr, prev| {
            if (!(curr.position > prev.position)) return error.InvalidStops;
        }
        var palette: Palette = undefined;
        var i: usize = 0;
        var left = decode(stops[0].rgb, space);
        for (stops[1..], 1..) |stop, k| {
            const right = decode(stop.rgb, space);
            const start = stops[k - 1].position;
            while (i <= last and unit(i) <= stop.position) : (i += 1) {
                const t: Vec = @splat((unit(i) - start) / (stop.position - start));
                palette.table[i] = encode(left + (right - left) * t, space);
            }
            left = right;
        }
        return palette;
    }

    fn unit(i: usize) f64 {
        return @as(f64, @floatFromInt(i)) / last;
    }

    /// Sample a validated mapping for a legend or an individual pixel.
    pub fn sample(self: *const Palette, mapping: color.Mapping, depth: f64) color.Pixel {
        if (!mapping.accepts(depth)) return mapping.invalid;
        return self.at(mapping.position(depth));
    }

    /// Look up a normalized coordinate in [0, 1].
    pub fn at(self: *const Palette, t: f64) color.Pixel {
        const i: usize = @intFromFloat(t * last + 0.5);
        const rgb = self.table[i];
        return .{ rgb[0], rgb[1], rgb[2], 255 };
    }
};

fn byte(x: f64) u8 {
    return @intFromFloat(std.math.clamp(x, 0, 1) * 255 + 0.5);
}

fn decode(rgb: Rgb, space: Space) Vec {
    var v: Vec = undefined;
    inline for (rgb, 0..) |c, i| {
        const x = @as(f64, @floatFromInt(c)) / 255;
        v[i] = if (space == .srgb) x else if (x <= 0.04045) x / 12.92 else std.math.pow(f64, (x + 0.055) / 1.055, 2.4);
    }
    return if (space == .oklab) toLab(v) else v;
}

fn encode(v: Vec, space: Space) Rgb {
    const rgb = if (space == .oklab) fromLab(v) else v;
    var result: Rgb = undefined;
    inline for (&result, 0..) |*c, i| {
        const x = std.math.clamp(rgb[i], 0, 1);
        c.* = byte(if (space == .srgb) x else if (x <= 0.0031308) 12.92 * x else 1.055 * std.math.pow(f64, x, 1.0 / 2.4) - 0.055);
    }
    return result;
}

fn dot(v: Vec, coeff: Vec) f64 {
    return @reduce(.Add, v * coeff);
}

fn toLab(rgb: Vec) Vec {
    const lms = Vec{
        std.math.cbrt(dot(rgb, .{ 0.4122214708, 0.5363325363, 0.0514459929 })),
        std.math.cbrt(dot(rgb, .{ 0.2119034982, 0.6806995451, 0.1073969566 })),
        std.math.cbrt(dot(rgb, .{ 0.0883024619, 0.2817188376, 0.6299787005 })),
    };
    return .{
        dot(lms, .{ 0.2104542553, 0.7936177850, -0.0040720468 }),
        dot(lms, .{ 1.9779984951, -2.4285922050, 0.4505937099 }),
        dot(lms, .{ 0.0259040371, 0.7827717662, -0.8086757660 }),
    };
}

fn fromLab(lab: Vec) Vec {
    const root = Vec{
        dot(lab, .{ 1, 0.3963377774, 0.2158037573 }),
        dot(lab, .{ 1, -0.1055613458, -0.0638541728 }),
        dot(lab, .{ 1, -0.0894841775, -1.2914855480 }),
    };
    const lms = root * root * root;
    return .{
        dot(lms, .{ 4.0767416621, -3.3077115913, 0.2309699292 }),
        dot(lms, .{ -1.2684380046, 2.6097574011, -0.3413193965 }),
        dot(lms, .{ -0.0041960863, -0.7034186147, 1.7076147010 }),
    };
}

test "published RGB8 anchors survive lookup, reversal and endpoints" {
    const t = std.testing;
    const normal = color.Mapping{ .near = 0, .far = 1 };
    const reverse = color.Mapping{ .near = 0, .far = 1, .reverse = true };
    for (std.enums.values(Preset)) |name| {
        const palette = Palette.init(name);
        if (name == .jet) {
            try t.expectEqual(Rgb{ 0, 0, 128 }, palette.table[0]);
            try t.expectEqual(Rgb{ 128, 0, 0 }, palette.table[4095]);
            continue;
        }
        const data = anchors(name);
        for (data, 0..) |rgb, i| {
            const x = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(data.len - 1));
            const expected = color.Pixel{ rgb[0], rgb[1], rgb[2], 255 };
            try t.expectEqual(expected, palette.sample(normal, x));
            try t.expectEqual(expected, palette.sample(reverse, 1 - x));
        }
    }
}

test "custom spaces preserve neutral ramp and give different midpoints" {
    const t = std.testing;
    const stops = [_]Stop{ .{ .position = 0, .rgb = .{ 0, 0, 0 } }, .{ .position = 1, .rgb = .{ 255, 255, 255 } } };
    for ([_]Space{ .srgb, .linear_rgb, .oklab }, [_]u8{ 128, 188, 99 }) |space, mid| {
        const p = try Palette.custom(&stops, space);
        try t.expectEqual(Rgb{ mid, mid, mid }, p.table[2048]);
        try t.expectEqual(stops[0].rgb, p.table[0]);
        try t.expectEqual(stops[1].rgb, p.table[4095]);
        for (p.table) |rgb| try t.expect(rgb[0] == rgb[1] and rgb[1] == rgb[2]);
    }
    const lab = decode(.{ 255, 0, 0 }, .oklab);
    inline for ([_]f64{ 0.62795536, 0.22486306, 0.12584630 }, 0..) |v, i| try t.expectApproxEqAbs(v, lab[i], 1e-7);
    try t.expectEqual(Rgb{ 255, 0, 0 }, encode(lab, .oklab));
}

test "nonuniform custom stops are validated and copied into the palette" {
    const t = std.testing;
    var stops = [_]Stop{ .{ .position = 0, .rgb = .{ 0, 0, 0 } }, .{ .position = 0.2, .rgb = .{ 255, 127, 19 } }, .{ .position = 1, .rgb = .{ 0, 0, 0 } } };
    const p = try Palette.custom(&stops, .srgb);
    stops[1].rgb = .{ 0, 0, 0 };
    try t.expectEqual(Rgb{ 255, 127, 19 }, p.table[819]);
    try t.expectError(error.InvalidStops, Palette.custom(&.{}, .srgb));
    try t.expectError(error.InvalidStops, Palette.custom(stops[0..2], .srgb));
    for ([_]f64{ 0, 1, -0.1, 1.1, std.math.nan(f64), std.math.inf(f64) }) |x| {
        stops[1].position = x;
        try t.expectError(error.InvalidStops, Palette.custom(&stops, .oklab));
    }
}
