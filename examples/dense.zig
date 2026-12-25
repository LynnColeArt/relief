//! Headless single-exposure reconstruction. Read one JSON request, write
//! packed row-major fields and solver diagnostics. No image codec required.
const std = @import("std");
const relief = @import("relief");
const r = relief.reconstruction;
const d = r.dense;
const h = r.hypotheses;
const Request = struct {
    width: usize,
    height: usize,
    periodic: bool = false,
    cam: relief.geometry.Camera = .{ .pitch_x = 1, .pitch_y = 1 },
    input: d.Input,
    options: d.Options = .{},
    start: ?[]const f64 = null,
    blind: bool = false,
    diagnostics: bool = false,
    tolerance: f64 = 1e-7,
    linear: bool = false,
    transverse: bool = false,
};
pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) return error.ExpectedInputAndOutputPaths;
    const dir = std.Io.Dir.cwd();
    const bytes = try dir.readFileAlloc(io, args[1], a, .limited(512 * 1024 * 1024));
    const q = try std.json.parseFromSliceLeaky(Request, a, bytes, .{});
    const grid = d.Grid{ .domain = .{ .width = q.width, .height = q.height, .periodic = q.periodic }, .cam = q.cam };
    const n = try grid.domain.validate();
    if (n == 0 or n != q.input.image.len) return error.ShapeMismatch;
    const mem = try a.alloc(u64, (try d.workspaceBytes(n) + 7) / 8);
    var solver = try d.Solver.init(grid, std.mem.sliceAsBytes(mem));
    const bank = h.bank();
    var single = [_]h.Candidate{.{ .light = q.input.model.light, .start = q.start }};
    const model = q.input.model;
    const taps = q.input.psf;
    const unsupported = model.pinhole != null or model.reflectance != null or
        q.input.anchors != null or taps.len != 1 or taps[0].x != 0 or taps[0].y != 0;
    if (q.blind and (unsupported or q.start != null or q.linear or
        model.albedo != 1 or model.power != 1 or model.ambient != 0)) return error.InvalidBlindModel;
    if (q.transverse and (q.blind or q.linear or q.start != null or !q.periodic or
        model.pinhole != null or model.reflectance != null or q.input.valid != null or
        model.light[0] != 0 or model.light[1] == 0 or model.light[2] >= 0 or
        taps.len != 1 or taps[0].x != 0 or taps[0].y != 0)) return error.UnsupportedTransverseModel;
    if (q.linear or q.transverse) {
        if (q.linear and (unsupported or q.start != null or q.input.valid != null)) return error.UnsupportedStart;
        const z = try a.alloc(f64, n);
        const req = try r.workspaceRequirements(q.width, q.height);
        const tmp = try a.alloc(u64, req.bytes / 8);
        const m = q.input.model;
        const info = try r.linearInto(grid.cam, grid.domain, .{
            .intensity = .{ .width = q.width, .height = q.height, .stride = q.width, .data = q.input.image },
            .light = m.light,
            .albedo = m.albedo,
            .power = m.power,
            .ambient = m.ambient,
            .stencil = m.stencil,
            .eta = 0.009,
        }, .{ .max_iterations = 4096 }, z, std.mem.sliceAsBytes(tmp));
        if (info.status != .converged and info.status != .no_information) return error.LinearStartFailed;
        single[0].start = z;
    }
    var frontal: [3]h.Candidate = undefined;
    var candidates: []const h.Candidate = if (q.blind) &bank else &single;
    if (!q.blind and q.start == null and q.input.anchors == null and model.pinhole == null and
        model.light[0] == 0 and model.light[1] == 0 and n > 1)
    {
        const pos = try a.alloc(f64, n);
        const neg = try a.alloc(f64, n);
        try h.frontalStarts(grid, pos, neg);
        frontal = .{ single[0], .{ .light = model.light, .start = pos }, .{ .light = model.light, .start = neg } };
        candidates = &frontal;
    }
    var mode: ?r.sampling.Mode = null;
    var alternatives: [2]h.Candidate = undefined;
    if (q.transverse) {
        const prior = single[0].start.?;
        const row = try a.alloc(f64, q.width);
        const exposure = relief.geometry.Height{
            .width = q.width,
            .height = q.height,
            .stride = q.width,
            .data = q.input.image,
        };
        const flat = -model.light[2] * model.albedo * model.power;
        const m = try r.sampling.detect(exposure, grid.cam.pitch_x, flat, row) orelse return error.NoTransverseMode;
        mode = m;
        for (row, 0..) |*v, i| v.* = m.height(i);
        var count: usize = 2;
        var sign: f64 = 1;
        var dc: f64 = 0;
        if (q.input.anchors) |obs| {
            if (obs.height.len != n or obs.precision.len != n) return error.ShapeMismatch;
            const hi, const lo = m.sites;
            if (!(obs.precision[hi] > 0 and obs.precision[lo] > 0)) return error.MissingProposedSites;
            const target = [2]f64{ obs.height[hi], obs.height[lo] };
            const base = [2]f64{ prior[hi], prior[lo] };
            sign = try m.orientation(target, base, 0) orelse return error.AmbiguousContrast;
            dc = 0.5 * ((target[0] - base[0] - sign * row[hi % q.width]) + (target[1] - base[1] - sign * row[lo % q.width]));
            count = 1;
        }
        for (alternatives[0..count]) |*c| {
            const z = try a.alloc(f64, n);
            for (z, prior, 0..) |*v, p, i| v.* = p + sign * row[i % q.width] + dc;
            c.* = .{ .light = model.light, .start = z };
            sign = -sign;
        }
        candidates = alternatives[0..count];
    }
    const reports = try a.alloc(d.Report, candidates.len);
    const fields = try a.alloc(f64, try std.math.mul(usize, n, candidates.len));
    const choice = try h.compare(&solver, q.input, q.options, candidates, q.tolerance, reports, fields);
    const valid = try a.alloc(u8, n);
    for (valid, 0..) |*v, i| v.* = @intFromBool(solver.measured(i));
    const diagnostics = if (q.diagnostics) try a.alloc(?d.Sample, fields.len) else null;
    const residuals = if (q.diagnostics) try a.alloc(f64, fields.len) else null;
    if (diagnostics) |samples| for (candidates, 0..) |candidate, j| {
        var input = q.input;
        input.model.light = candidate.light;
        const z = fields[j * n ..][0..n];
        for (samples[j * n ..][0..n], 0..) |*v, i| v.* = grid.sample(input.model, z, i);
        // Evaluate residuals at the retained solution without another step.
        var options = q.options;
        options.outer = 0;
        _ = try solver.solve(input, options, z);
        @memcpy(residuals.?[j * n ..][0..n], solver.residuals());
    };
    const out = try dir.createFile(io, args[2], .{});
    defer out.close(io);
    var buf: [65536]u8 = undefined;
    var file = out.writer(io, &buf);
    try std.json.Stringify.value(.{
        .choice = choice,
        .mode = mode,
        .reports = reports,
        .fields = fields,
        .labels = solver.labels,
        .valid = valid,
        .initial = single[0].start,
        .samples = diagnostics,
        .residuals = residuals,
        .rows = solver.rows,
        .candidates = candidates,
    }, .{}, &file.interface);
    try file.interface.flush();
}
