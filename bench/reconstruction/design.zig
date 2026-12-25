//! Thin C ABI for driving the production selector from the NumPy experiment.
const design = @import("relief").reconstruction.design;
export fn selectDepth(k: usize, n: usize, w: [*]const f64, m: [*]const f64, v: [*]const f64, used: [*]const u8) usize {
    const size = @import("std").math.mul(usize, n, k) catch return n;
    const choice = design.next(w[0..k], m[0..size], v[0..size], used[0..n]) catch return n;
    return if (choice) |c| c.site else n;
}
