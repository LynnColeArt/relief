//! Five-variable column-pivoted Householder QR. Append damping rows
//! only for trial steps. Rank belongs to the undamped data Jacobian.
const std = @import("std");
pub const Vec = [5]f64;
const Matrix = [5]Vec;
pub const capacity = 33 * 33;
pub const Diagnostics = struct { rank: usize, ratio: f64 };
pub const Work = struct {
    columns: [6][capacity + 10]f64,
    order: [5]usize,

    pub fn factor(self: *Work, n: usize, damping: f64) void {
        self.order = .{ 0, 1, 2, 3, 4 };
        const a = &self.columns;
        for (a, 0..) |*col, i| {
            @memset(col[n .. n + 5], 0);
            if (i < 5) col[n + i] = @sqrt(damping);
        }
        const m = n + 5;
        for (0..5) |k| {
            var best = k;
            var norm: f64 = 0;
            for (k..5) |j| {
                const v = a[j][k..m];
                const s = dot(v, v);
                if (s > norm) {
                    norm = s;
                    best = j;
                }
            }
            if (norm == 0) break;
            if (best != k) {
                std.mem.swap(usize, &self.order[k], &self.order[best]);
                for (a[k][0..m], a[best][0..m]) |*x, *y| std.mem.swap(f64, x, y);
            }
            const u = a[k][k..m];
            const diag = if (u[0] >= 0) -@sqrt(norm) else @sqrt(norm);
            u[0] -= diag;
            const inv = 1 / (diag * u[0]);
            for (k + 1..6) |j| {
                const v = a[j][k..m];
                const scale = dot(u, v) * inv;
                for (v, u) |*x, y| x.* += scale * y;
            }
            u[0] = diag;
        }
    }
    pub fn solve(self: *const Work) Vec {
        var x: Vec = undefined;
        for (0..5) |i| {
            const k = 4 - i;
            var b = self.columns[5][k];
            for (k + 1..5) |j| b -= self.columns[j][k] * x[self.order[j]];
            x[self.order[k]] = b / self.columns[k][k];
        }
        return x;
    }
    // One-sided Jacobi SVD on the triangular factor, without squaring
    // the condition number through the normal equations.
    pub fn diagnostics(self: *const Work) Diagnostics {
        var a: Matrix = @splat(@splat(0));
        for (&a, 0..) |*v, i| @memcpy(v[0 .. i + 1], self.columns[i][0 .. i + 1]);
        for (0..24) |_| {
            var changed = false;
            for (0..5) |i| for (i + 1..5) |j| {
                const x = &a[i];
                const y = &a[j];
                const xx = dot(x, x);
                const yy = dot(y, y);
                const xy = dot(x, y);
                if (@abs(xy) <= 1e-14 * @sqrt(xx * yy)) continue;
                const t = (yy - xx) / (2 * xy);
                const s = std.math.copysign(@as(f64, 1), t) / (@abs(t) + @sqrt(1 + t * t));
                const c = 1 / @sqrt(1 + s * s);
                for (x, y) |*u, *v| {
                    const old = u.*;
                    u.* = c * (old - s * v.*);
                    v.* = c * (s * old + v.*);
                }
                changed = true;
            };
            if (!changed) break;
        }
        var sigma: Vec = undefined;
        for (&a, 0..) |*v, i| sigma[i] = @sqrt(dot(v, v));
        const top = std.mem.max(f64, &sigma);
        var rank: usize = 0;
        for (0..5) |i| rank += @intFromBool(sigma[i] > 1e-9 * top);
        return .{ .rank = rank, .ratio = if (top == 0) 0 else std.mem.min(f64, &sigma) / top };
    }
};
fn dot(a: []const f64, b: []const f64) f64 {
    @setFloatMode(.optimized);
    var s: f64 = 0;
    for (a, b) |x, y| s += x * y;
    return s;
}

test "pivoted QR matches known SVD under left and right rotations" {
    var w: Work = undefined;
    const singular = Vec{ 0.002, 4, 0.1, 2, 0.5 };
    for ([_]bool{ false, true }) |drop| {
        for (&w.columns) |*col| @memset(col[0..6], 0);
        for (singular, 0..) |s, i| w.columns[i][i] = if (drop and i == 0) 0 else s;
        for (0..4) |i| {
            for (0..5) |j| {
                const x = &w.columns[i][j];
                const y = &w.columns[i + 1][j];
                const old = x.*;
                x.* = 0.8 * old + 0.6 * y.*;
                y.* = 0.8 * y.* - 0.6 * old;
            }
            for (0..5) |j| {
                const x = &w.columns[j][i];
                const y = &w.columns[j][i + 1];
                const old = x.*;
                x.* = 0.6 * old - 0.8 * y.*;
                y.* = 0.8 * old + 0.6 * y.*;
            }
        }
        w.factor(6, 0);
        const d = w.diagnostics();
        try std.testing.expectEqual(@as(usize, if (drop) 4 else 5), d.rank);
        try std.testing.expectApproxEqAbs(if (drop) @as(f64, 0) else 0.0005, d.ratio, 1e-13);
    }
}
