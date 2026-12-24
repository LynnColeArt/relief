//! An analytic scene. Paint and depth share silhouettes, never luminance.
const std = @import("std");
pub const Sample = struct { paint: u24, depth: f32 };
const horizon = 0.54;
const ink = 0x192440;

fn mix(a: u24, b: u24, fraction: f64) u24 {
    const t = std.math.clamp(fraction, 0, 1);
    var result: u24 = 0;
    inline for (.{ 0, 8, 16 }) |shift| {
        const lo: f64 = @floatFromInt((a >> shift) & 255);
        const hi: f64 = @floatFromInt((b >> shift) & 255);
        result |= @as(u24, @intFromFloat(lo + (hi - lo) * t + 0.5)) << shift;
    }
    return result;
}

fn hash(i: u32) f64 {
    var v = i *% 0x9e3779b9;
    v = (v ^ (v >> 16)) *% 0x85ebca6b;
    return @as(f64, @floatFromInt(v ^ (v >> 13))) / 4294967296.0;
}

fn noise(x: f64) f64 {
    const i: u32 = @intFromFloat(@floor(x));
    const t = x - @floor(x);
    return hash(i) * (1 - t) + hash(i + 1) * t;
}

fn ridge(x: f64) f64 {
    var sum: f64 = 0;
    var scale: f64 = 5;
    while (scale < 1200) : (scale *= 2.13) sum += (noise(x * scale) - 0.5) / scale;
    return sum;
}

const Sun = struct {
    const x = 0.354;
    const y = 0.339;
    const radius = 0.071;
};

fn sky(x: f64, y: f64) u24 {
    const dx = x - Sun.x;
    const dy = y - Sun.y;
    const r = @sqrt(dx * dx + dy * dy);
    const dusk = if (y < 0.29) mix(0x293468, 0xef9990, y / 0.29) else mix(0xef9990, 0xffdf9b, (y - 0.29) / 0.16);
    const glow = mix(dusk, 0xffc77c, 0.84 - r * 2.55);
    if (r <= Sun.radius) return 0xfff4ca;
    const cloud = noise(y * 104 + x * 1.75 + 17) + noise(x * 6 + y * 14);
    if (cloud > 1.31) return mix(glow, 0xffdfab, (cloud - 1.31) * 0.8);
    return glow;
}

const Ridge = struct { top: f64, paint: u24, depth: f32 };
pub const Column = struct {
    layers: [4]Ridge,

    pub fn init(x: f64) Column {
        const edge = @abs(x - 0.45);
        const trees = 0.016 * noise(463 * x) + 0.012 * noise(179 * x);
        return .{ .layers = .{
            .{ .top = 0.63 - 0.39 * edge + 0.31 * ridge(8 + x) - trees, .paint = 0x263052, .depth = 0.87 },
            .{ .top = 0.55 - 0.36 * edge + 0.38 * ridge(6 + x) - trees * 0.45, .paint = 0x564670, .depth = 0.91 },
            .{ .top = 0.50 - 0.39 * edge + 0.49 * ridge(4 + x), .paint = 0x926084, .depth = 0.95 },
            .{ .top = 0.436 - 0.29 * edge + 0.56 * ridge(2 + x), .paint = 0xd17b83, .depth = 0.98 },
        } };
    }

    fn land(self: Column, x: f64, y: f64) Sample {
        for (self.layers) |layer| {
            if (y >= layer.top) return .{ .paint = mix(layer.paint, 0xffc390, (y - layer.top) * 0.7), .depth = layer.depth };
        }
        return .{ .paint = sky(x, y), .depth = 1 };
    }

    pub fn sample(self: Column, x: f64, y: f64) Sample {
        if (boat(x, y)) |paint| return .{ .paint = paint, .depth = 0.58 };
        if (y < horizon) {
            if (bird(x, y, 0.177, 0.228, 0.022) or bird(x, y, 0.224, 0.194, 0.016) or bird(x, y, 0.134, 0.181, 0.012))
                return .{ .paint = ink, .depth = 0.82 };
            return self.land(x, y);
        }
        const t = (y - horizon) / (1 - horizon);
        const streak = hash(@intFromFloat(y * 560));
        const wave = noise(16 * x + @floor(y * 420) * 73);
        const wobble = (streak + wave - 1) * (0.012 + 0.065 * t);
        const reflection = self.land(x, 2 * horizon - y + wobble).paint;
        var water = mix(reflection, 0x202b54, 0.25 + 0.79 * t);
        water = mix(water, 0xffbd9f, (wave - 0.34) * 0.39);
        const distance = @abs(x - Sun.x + wobble);
        if (distance < (0.041 + 0.14 * t) * wave * wave)
            water = mix(water, 0xffedac, 0.97 - t * 0.58);
        if (y >= 0.696) {
            if (boat(x + wobble, 1.392 - y + 0.014 * (wave - 0.5))) |paint|
                water = mix(water, paint, (0.82 - t * 0.56) * streak + 0.16);
        }
        return .{ .paint = water, .depth = @floatCast(1 - t) };
    }
};

fn bird(x: f64, y: f64, cx: f64, cy: f64, size: f64) bool {
    const u = @abs(x - cx) / size;
    return u < 1 and @abs((y - cy) / size + u * (0.85 - 0.6 * u)) < 0.095 * (1 - u);
}

fn boat(x: f64, y: f64) ?u24 {
    const u = x - 0.61;
    if (@abs(u) > 0.21 or y < 0.213 or y >= 0.696) return null;
    // Mast, pennant and stays.
    if (@abs(u) < 0.0022) return ink;
    if (u > 0 and u < 0.065 and @abs(y - 0.231 + u * 0.075) < 0.012 * (1 - u / 0.065)) return 0xee4631;
    const v = (y - 0.255) / 0.395;
    if (v > 0 and y <= 0.664 - 0.47 * u * u and (@abs(u + 0.189 * v) < 0.00075 or @abs(u - 0.139 * v) < 0.00065)) return ink;
    // Curved jib and battened mainsail.
    if (v > 0 and v < 1) {
        const left = -0.18 * v + 0.017 * @sin(v * std.math.pi);
        if (u < -0.008 and u > left and v < 0.918 - 0.36 * u) {
            const f = u / left;
            if (f > 0.95) return 0xf18551;
            return mix(0xffae63, 0xffedac, f);
        }
        const right = 0.121 * v + 0.034 * @sin(v * std.math.pi);
        if (u > 0.007 and u < right and v < 0.94 - 0.26 * u) {
            if (v < 0.235 or (v > 0.265 and v < 0.316)) return 0xd44c38;
            if (@mod(v + u * 0.26, 0.155) < 0.004) return 0xe4a36b;
            return mix(0xfff4cf, 0xf4b577, u / right);
        }
    }
    if (u > 0 and u < 0.136 and @abs(y - 0.63 + 0.105 * u) < 0.002) return ink;
    if (y > 0.642 and @abs(u - 0.014) < 0.045 + (y - 0.642) * 0.6) {
        if (y < 0.646 or y > 0.658) return ink;
        return if (@mod(u + 0.1, 0.022) < 0.005) ink else 0xffbd73;
    }
    const gunwale = 0.664 - 0.47 * u * u;
    if (y >= gunwale and u > -0.202 + 1.45 * (y - 0.645) and u < 0.153 - 0.65 * (y - 0.645)) {
        if (y - gunwale < 0.004) return 0xffb362;
        if (y > 0.688) return 0xb8493c;
        return ink;
    }
    return null;
}
