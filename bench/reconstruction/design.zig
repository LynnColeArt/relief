//! Thin C ABI for driving the production selector from the NumPy experiment.
const design = @import("relief").reconstruction.design;
export fn selectDepth(k: usize, n: usize, w: [*]const f64, m: [*]const f64, v: [*]const f64, used: [*]const u8) usize {
    const size = @import("std").math.mul(usize, n, k) catch return n;
    const choice = design.next(w[0..k], m[0..size], v[0..size], used[0..n]) catch return n;
    return if (choice) |c| c.site else n;
}

/// Each candidate supplies two contiguous image derivative columns.
export fn screenPairs(k: usize, n: usize, residual: [*]const f64, columns: [*]const f64, output: [*]f64) bool {
    for (0..k) |i| {
        const pair = columns[2 * i * n ..][0 .. 2 * n];
        const p = design.propose(residual[0..n], pair[0..n], pair[n..]) catch return false;
        output[3 * i] = if (p) |fit| fit.reduction else -1;
        output[3 * i + 1] = if (p) |fit| fit.coefficients[0] else 0;
        output[3 * i + 2] = if (p) |fit| fit.coefficients[1] else 0;
    }
    return true;
}

export fn scoreExtensions(k: usize, gram: [*]const [3]f64, rhs: [*]const [2]f64, prior: f64, out: [*][6]f64) bool {
    for (0..k) |i| {
        const e = design.evidence(gram[i], rhs[i], prior) catch return false;
        out[i] = e.mean ++ e.covariance ++ [1]f64{e.log_bayes_factor};
    }
    return true;
}
