//! Revisit the two signed optima of a fixed Atlas VI frequency.
//! No reference parameters, true wave count or second exposure enter here.
const std = @import("std");
const spec = @import("spectrum.zig");
const joint = @import("joint.zig");
const fisher = @import("fisher.zig");
const cancel = @import("cancellation.zig");
const Light = @import("reference/light.zig").Light;
const Z = spec.Complex;
const K = spec.Vector;
const pixels = spec.n * spec.n;

pub const Branch = struct {
    ks: [4]K = undefined,
    z: [8]f64 = undefined,
    sse: f64,
    count: usize,

    pub fn init(comptime count: usize, ks: [count]K, solution: anytype) Branch {
        var b = Branch{ .count = count, .sse = solution.sse };
        b.ks[0..count].* = ks;
        b.z[0 .. 2 * count].* = solution.z;
        return b;
    }

    fn contrast(self: Branch, i: usize, light: Light) f64 {
        const d = cancel.transfer(self.ks[i], light);
        return d * d * (self.z[2 * i] * self.z[2 * i] + self.z[2 * i + 1] * self.z[2 * i + 1]);
    }

    fn drop(self: Branch, index: usize, image: *const spec.Image, light: Light) ?Branch {
        inline for (1..4) |size| if (self.count == size + 1) {
            var ks: [size]K = undefined;
            var seed: @Vector(2 * size, f64) = undefined;
            inline for (&ks, 0..) |*k, i| {
                const j = if (i < index) i else i + 1;
                k.* = self.ks[j];
                seed[2 * i] = self.z[2 * j];
                seed[2 * i + 1] = self.z[2 * j + 1];
            }
            const fit = joint.Fitter(size).init(ks, light).fit(image, seed);
            // Do not double-count an optimizer crossing into the other sign.
            if (fit.z[0] * self.z[0] + fit.z[1] * self.z[1] <= 0) return null;
            const primary = fit.z[0] * fit.z[0] + fit.z[1] * fit.z[1];
            inline for (1..size) |i| if (fit.z[2 * i] * fit.z[2 * i] + fit.z[2 * i + 1] * fit.z[2 * i + 1] > primary) return null;
            return init(size, ks, fit);
        };
        unreachable;
    }
};

pub const Pair = struct { best: Branch, other: Branch };
pub const Decision = struct {
    height: Z,
    count: u8,
    residual: f64,
    gap: f64,
    local: f64,
    sign: f64,
    repeatability: f64,
    supports: u8,
    reversed: bool,
};

// Each removed complex mode saves log(N) in BIC log weight. Prior
// inclusion odds 3:477 reflect three companion slots in 480 bins.
const dropBonus = @log(@as(f64, pixels)) + @log(477.0 / 3.0);
const Evidence = struct {
    mode: Branch,
    peak: f64,
    mass: f64,
    fn add(self: *Evidence, b: Branch, score: f64) void {
        if (score > self.peak) {
            self.mass = self.mass * @exp(self.peak - score) + 1;
            self.mode = b;
            self.peak = score;
        } else self.mass += @exp(score - self.peak);
    }
    fn total(self: Evidence) f64 {
        return self.peak + @log(self.mass);
    }
};

pub fn resolve(pair: Pair, image: *const spec.Image, light: Light, sd: f64) ?Decision {
    const scale = 0.5 / (sd * sd);
    var a = Evidence{ .mode = pair.best, .peak = 0, .mass = 1 };
    var b = Evidence{ .mode = pair.other, .peak = (pair.best.sse - pair.other.sse) * scale, .mass = 1 };
    var supports: u8 = 1;
    for (1..pair.best.count) |j| {
        // Use the union of weak companions so both signs get the same models.
        const weak = @min(pair.best.contrast(j, light), pair.other.contrast(j, light));
        if (weak > 128 * sd * sd / pixels) continue;
        const left = pair.best.drop(j, image, light) orelse continue;
        const right = pair.other.drop(j, image, light) orelse continue;
        a.add(left, (pair.best.sse - left.sse) * scale + dropBonus);
        b.add(right, (pair.best.sse - right.sse) * scale + dropBonus);
        supports += 1;
    }
    const delta = b.total() - a.total();
    const best = if (delta > 0) b.mode else a.mode;
    inline for (1..5) |count| if (best.count == count) {
        const model = joint.Fitter(count).init(best.ks[0..count].*, light);
        var z: @Vector(2 * count, f64) = best.z[0 .. 2 * count].*;
        const info = fisher.targetInformation(count, model.evaluate(z, image), sd) orelse return null;
        const height = Z.init(z[0], z[1]);
        const clean = model.predict(z);
        z[0] = -z[0];
        z[1] = -z[1];
        const distance = fisher.projectedDistance(count, model.evaluate(z, &clean), sd) orelse 0;
        return .{
            .height = height,
            .count = count,
            .residual = best.sse / (sd * sd * (pixels - 2 * count)),
            .gap = 2 * @abs(delta),
            .local = 1 - @exp(-(z[0] * z[0] + z[1] * z[1]) * info / 72),
            .sign = 1 / (1 + @exp(-@abs(delta))),
            .repeatability = fisher.cdf(distance / 2),
            .supports = supports,
            .reversed = delta > 0,
        };
    };
    unreachable;
}

test "evidence accumulation preserves near ties at large log weights" {
    const dummy = Branch{ .count = 1, .sse = 0 };
    var a = Evidence{ .mode = dummy, .peak = 0, .mass = 1 };
    a.add(dummy, 1000);
    a.add(dummy, 1000);
    a.add(dummy, -1000);
    try std.testing.expectApproxEqAbs(1000 + @log(@as(f64, 2)), a.total(), 1e-12);
}

test "reflection-invariant tile has equal sign evidence and chance repeatability" {
    const light = Light.tilted(90);
    const ks = [_]K{ .{ .x = 4, .y = 0 }, .{ .x = 0, .y = 3 } };
    const model = joint.Fitter(2).init(ks, light);
    const z = @Vector(4, f64){ 0.2, 0, 0.01, 0 };
    const image = model.predict(z);
    const a = Branch.init(2, ks, model.fit(&image, z));
    const b = Branch.init(2, ks, model.fit(&image, .{ -0.2, 0, 0.01, 0 }));
    const d = resolve(.{ .best = a, .other = b }, &image, light, 0.00125).?;
    try std.testing.expectApproxEqAbs(0.5, d.sign, 1e-9);
    try std.testing.expectApproxEqAbs(0.5, d.repeatability, 1e-9);
}

test "either sign can win on the same crossed surface" {
    const light = Light.tilted(90);
    const ks = [_]K{ .{ .x = 4, .y = 0 }, .{ .x = 5, .y = 3 } };
    const model = joint.Fitter(2).init(ks, light);
    for ([_]f64{ 0.2, -0.2 }) |h| {
        const z = @Vector(4, f64){ h, 0, 0.01, 0 };
        const image = model.predict(z);
        const a = Branch.init(2, ks, model.fit(&image, z));
        const b = Branch.init(2, ks, model.fit(&image, .{ -h, 0, 0.01, 0 }));
        const d = resolve(.{ .best = a, .other = b }, &image, light, 0.00125).?;
        try std.testing.expect(d.sign > 0.99 and d.repeatability > 0.9);
        try std.testing.expectApproxEqAbs(h, d.height.re, 1e-9);
    }
}

test "a spurious weak companion is removed symmetrically" {
    const light = Light.tilted(90);
    const ks = [_]K{ .{ .x = 4, .y = 0 }, .{ .x = 5, .y = 3 }, .{ .x = -2, .y = 1 } };
    const model = joint.Fitter(3).init(ks, light);
    const z = @Vector(6, f64){ 0.2, 0, 0.01, 0, 0, 0 };
    const image = model.predict(z);
    const a = Branch.init(3, ks, model.fit(&image, z));
    const b = Branch.init(3, ks, model.fit(&image, .{ -0.2, 0, 0.01, 0, 0, 0 }));
    const d = resolve(.{ .best = a, .other = b }, &image, light, 0.00125).?;
    try std.testing.expectEqual(2, d.supports);
    try std.testing.expectEqual(2, d.count);
    try std.testing.expect(!d.reversed);
    try std.testing.expectApproxEqAbs(0.2, d.height.re, 1e-9);
}
