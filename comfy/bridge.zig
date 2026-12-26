//! Packed f64 input and depth, RGB f32 normals and scalar f32 absolute error.
//! The caller owns all planes. Each call has its own solver and workspace.
const std = @import("std");
const dense = @import("relief").reconstruction.dense;

export fn relief_solve(
    width: usize,
    height: usize,
    image: [*]const f64,
    light: *const dense.Light,
    steps: usize,
    smoothing: f64,
    depth: [*]f64,
    normals: [*][3]f32,
    residual: [*]f32,
) [*:0]const u8 {
    const grid = dense.Grid{
        .domain = .{ .width = width, .height = height },
        .cam = .{ .pitch_x = 1, .pitch_y = 1 },
    };
    const n = grid.domain.validate() catch |err| return @errorName(err);
    const bytes = dense.workspaceBytes(n) catch |err| return @errorName(err);
    const alloc = std.heap.page_allocator;
    const memory = alloc.alignedAlloc(u8, .@"8", bytes) catch return "OutOfMemory";
    defer alloc.free(memory);
    var solver = dense.Solver.init(grid, memory) catch |err| return @errorName(err);
    const model = dense.Model{ .light = light.* };
    const report = solver.solve(.{ .model = model, .image = image[0..n] }, .{
        .outer = steps,
        .inner = 50,
        .eta = smoothing,
    }, null) catch |err| return @errorName(err);
    if (report.status == .numerical_failure or report.status == .no_information)
        return @tagName(report.status);

    @memcpy(depth[0..n], solver.heights());
    for (solver.residuals(), 0..) |e, i| {
        const normal = (grid.sample(model, solver.heights(), i) orelse return "MissingNormal").normal;
        // Camera axes are right, down, away. Encode right, up, toward.
        normals[i] = .{
            @floatCast(0.5 + 0.5 * normal.x),
            @floatCast(0.5 - 0.5 * normal.y),
            @floatCast(0.5 - 0.5 * normal.z),
        };
        residual[i] = @floatCast(@abs(e));
    }
    return @tagName(report.status);
}

// Lighting codes are manual (0), inferred (1) and opposite inferred (2).
export fn relief_natural(
    width: usize,
    height: usize,
    rgb: [*]const [3]f32,
    lighting: u8,
    azimuth: f32,
    convexity: f32,
    radius: usize,
    depth: [*]f32,
    confidence: [*]f32,
    stats: *[3]f32,
) [*:0]const u8 {
    const n = std.math.mul(usize, width, height) catch return "Overflow";
    const natural = @import("relief").reconstruction.natural;
    const options = natural.Options{
        .azimuth = if (lighting == 0) azimuth else null,
        .flip_auto = lighting == 2,
        .convexity = convexity,
        .radius = radius,
    };
    const report = natural.solve(std.heap.page_allocator, width, height, rgb[0..n], options, depth[0..n], confidence[0..n]) catch |err| return @errorName(err);
    stats.* = .{ report.azimuth, report.exposure, report.anisotropy };
    return "ok";
}

export fn relief_portrait(
    width: usize,
    height: usize,
    rgb: [*]const [3]f32,
    mask: ?[*]const f32,
    contrast: f32,
    detail: f32,
    distance: [*]f32,
    coverage: [*]f32,
    relief: [*]f32,
    support: [*]f32,
) [*:0]const u8 {
    const n = std.math.mul(usize, width, height) catch return "Overflow";
    const portrait = @import("relief").reconstruction.portrait;
    const result = portrait.solve(std.heap.page_allocator, width, height, rgb[0..n], .{
        .mask = if (mask) |m| m[0..n] else null,
        .contrast = contrast,
        .detail = detail,
    }, distance[0..n], coverage[0..n], relief[0..n], support[0..n]) catch |err| return @errorName(err);
    return @tagName(result.status);
}

export fn relief_spectral(n: usize, distance: [*]const f32, output: [*][3]u8) void {
    const palette = @import("relief").color.Palette.init(.spectral);
    for (distance[0..n], output[0..n]) |z, *c| {
        c.* = palette.sample(.{ .near = 0, .far = 1 }, z)[0..3].*;
    }
}

export fn relief_scene(width: usize, height: usize, rgb: [*]const [3]f32, scale: f32, vertical: f32, labels: [*]u32, distance: [*]f32, prior: [*]f32, stats: *[3]usize) [*:0]const u8 {
    const n = std.math.mul(usize, width, height) catch return "Overflow";
    const result = @import("relief").reconstruction.scene.solve(std.heap.page_allocator, width, height, rgb[0..n], .{ .scale = scale, .vertical = vertical }, labels[0..n], distance[0..n], prior[0..n]) catch |err| return @errorName(err);
    stats.* = .{ result.regions, result.junctions, result.conflicts };
    return "ok";
}

export fn relief_facade(width: usize, height: usize, rgb: [*]const [3]f32, stats: *[4]f32) [*:0]const u8 {
    const n = std.math.mul(usize, width, height) catch return "Overflow";
    const result = @import("relief").reconstruction.facade.solve(std.heap.page_allocator, width, height, rgb[0..n]) catch |err| return @errorName(err);
    stats.* = .{ result.gradient, result.offset, @floatFromInt(result.lines), @floatFromInt(result.inliers) };
    return @tagName(result.status);
}

export fn relief_refine_facade(width: usize, height: usize, rgb: [*]const [3]f32, mask: [*]const f32, distance: [*]f32, stats: *[4]f32) [*:0]const u8 {
    const n = std.math.mul(usize, width, height) catch return "Overflow";
    const result = @import("relief").reconstruction.facade.refine(std.heap.page_allocator, width, height, rgb[0..n], mask[0..n], distance[0..n]) catch |err| return @errorName(err);
    stats.* = .{ result.gradient, result.offset, @floatFromInt(result.lines), @floatFromInt(result.inliers) };
    return @tagName(result.status);
}

export fn relief_architecture(width: usize, height: usize, rgb: [*]const [3]f32, distance: [*]f32, selection: [*]f32, detail: f32, stats: *[3]f32) [*:0]const u8 {
    const n = std.math.mul(usize, width, height) catch return "Overflow";
    const r = @import("relief").reconstruction.architecture.refine(std.heap.page_allocator, width, height, rgb[0..n], distance[0..n], selection[0..n], detail) catch |err| return @errorName(err);
    stats.* = .{ r.gradient, r.coverage, @floatFromInt(r.windows) };
    return "ok";
}

export fn relief_ownership(width: usize, height: usize, rgb: [*]const [3]f32, depth: [*]const f32, scale: f32, sigma: f32, boundary: f32, max_kind: u8, ids: [*]u32, kinds: [*]u8, fit: [*]f32, stats: *[6]usize) [*:0]const u8 {
    var light: [2]f32 = undefined;
    return relief_joint_ownership(width, height, rgb, depth, scale, sigma, boundary, max_kind, 0, 0, 0, 1, ids, kinds, fit, stats, &light);
}

export fn relief_joint_ownership(width: usize, height: usize, rgb: [*]const [3]f32, depth: [*]const f32, scale: f32, sigma: f32, boundary: f32, max_kind: u8, strength: f32, manual: u8, azimuth: f32, slant: f32, ids: [*]u32, kinds: [*]u8, fit: [*]f32, stats: *[6]usize, light: *[2]f32) [*:0]const u8 {
    return relief_boundary_ownership(width, height, rgb, depth, scale, sigma, boundary, max_kind, strength, manual, azimuth, slant, 0, ids, kinds, fit, stats, light);
}

export fn relief_boundary_ownership(width: usize, height: usize, rgb: [*]const [3]f32, depth: [*]const f32, scale: f32, sigma: f32, boundary: f32, max_kind: u8, strength: f32, manual: u8, azimuth: f32, slant: f32, transport: f32, ids: [*]u32, kinds: [*]u8, fit: [*]f32, stats: *[6]usize, light: *[2]f32) [*:0]const u8 {
    return relief_staged_ownership(width, height, rgb, depth, scale, sigma, boundary, max_kind, strength, manual, azimuth, slant, transport, 0, ids, kinds, fit, stats, light);
}

export fn relief_staged_ownership(width: usize, height: usize, rgb: [*]const [3]f32, depth: [*]const f32, scale: f32, sigma: f32, boundary: f32, max_kind: u8, strength: f32, manual: u8, azimuth: f32, slant: f32, transport: f32, stage: u8, ids: [*]u32, kinds: [*]u8, fit: [*]f32, stats: *[6]usize, light: *[2]f32) [*:0]const u8 {
    return relief_refined_ownership(width, height, rgb, depth, scale, sigma, boundary, max_kind, strength, manual, azimuth, slant, transport, stage, 0, ids, kinds, fit, stats, light);
}

export fn relief_refined_ownership(width: usize, height: usize, rgb: [*]const [3]f32, depth: [*]const f32, scale: f32, sigma: f32, boundary: f32, max_kind: u8, strength: f32, manual: u8, azimuth: f32, slant: f32, transport: f32, stage: u8, passes: u8, ids: [*]u32, kinds: [*]u8, fit: [*]f32, stats: *[6]usize, light: *[2]f32) [*:0]const u8 {
    return relief_structural_ownership(width, height, rgb, depth, scale, sigma, boundary, max_kind, strength, manual, azimuth, slant, transport, stage, passes, 0, ids, kinds, fit, stats, light, null);
}

export fn relief_structural_ownership(width: usize, height: usize, rgb: [*]const [3]f32, depth: [*]const f32, scale: f32, sigma: f32, boundary: f32, max_kind: u8, strength: f32, manual: u8, azimuth: f32, slant: f32, transport: f32, stage: u8, passes: u8, structural: u8, ids: [*]u32, kinds: [*]u8, fit: [*]f32, stats: *[6]usize, light: *[2]f32, extra: ?*[11]usize) [*:0]const u8 {
    if (stage > 3) return "InvalidParameter";
    const n = std.math.mul(usize, width, height) catch return "Overflow";
    if (max_kind > 2) return "InvalidParameter";
    const rec = @import("relief").reconstruction;
    const options: rec.ownership.Options = .{ .scale = scale, .sigma = sigma, .boundary = boundary, .transport = transport, .transport_stage = @enumFromInt(stage), .reassign_passes = passes, .max_kind = @enumFromInt(max_kind), .shading = .{ .strength = strength, .azimuth = if (manual == 1) azimuth else null, .slant = slant } };
    if (structural > 5) return "InvalidParameter";
    if (extra) |e| e.* = @splat(0);
    const r = if (structural == 0) rec.ownership.solve(std.heap.page_allocator, width, height, rgb[0..n], depth[0..n], options, ids[0..n], kinds[0..n], fit[0..n]) catch |err| return @errorName(err) else blk: {
        const result = rec.structure.solve(std.heap.page_allocator, width, height, rgb[0..n], depth[0..n], options, @enumFromInt(structural - 1), ids[0..n], kinds[0..n], fit[0..n]) catch |err| return @errorName(err);
        if (extra) |e| e.* = [_]usize{ result.links.supported, result.links.links } ++ result.counts;
        break :blk result.cut;
    };
    stats.* = .{ r.leaves, r.owners, r.models[0], r.models[1], r.models[2], @intFromBool(r.prior_fallback) };
    light.* = .{ @floatFromInt(@intFromEnum(r.lighting)), @floatCast(r.azimuth) };
    return "ok";
}

export fn relief_multiscale(width: usize, height: usize, rgb: [*]const [3]f32, prior: [*]const f32, mask: [*]const f32, levels: u8, manual: u8, lx: f32, ly: f32, out: [*]f32, stats: *[4]f32) [*:0]const u8 {
    return relief_bands(width, height, rgb, prior, mask, levels, manual, lx, ly, 0, out, stats);
}

export fn relief_bands(width: usize, height: usize, rgb: [*]const [3]f32, prior: [*]const f32, mask: [*]const f32, levels: u8, manual: u8, lx: f32, ly: f32, bands: u8, out: [*]f32, stats: *[4]f32) [*:0]const u8 {
    if (bands > 2) return "InvalidParameter";
    const n = std.math.mul(usize, width, height) catch return "Overflow";
    const report = @import("relief").reconstruction.multiscale.solve(std.heap.page_allocator, width, height, rgb[0..n], prior[0..n], mask[0..n], .{ .bands = @enumFromInt(bands), .levels = levels, .light = if (manual != 0) .{ lx, ly } else null }, out[0..n]) catch |err| return @errorName(err);
    stats.* = .{ report.light[0], report.light[1], report.correlation, if (report.refined) 1 else 0 };
    return "ok";
}

export fn relief_pose(w: usize, h: usize, rgb: [*]const [3]f32, prior: [*]const f32, mask: [*]const f32, templates: [*]const @import("relief").reconstruction.pose.Template, count: usize, base: [*]f32, out: [*]f32, stats: *[9]f32) [*:0]const u8 {
    const n = std.math.mul(usize, w, h) catch return "Overflow";
    const r = (@import("relief").reconstruction.pose.solve(std.heap.page_allocator, w, h, rgb[0..n], prior[0..n], mask[0..n], templates[0..count], base[0..n], out[0..n]) catch |err| return @errorName(err)) orelse return "unsupported";
    stats.* = r.degrees ++ r.light ++ [4]f32{ r.overlap, r.correlation, @floatFromInt(r.initial_index), @floatFromInt(r.index) };
    return "ok";
}

export fn relief_correspondence(w: usize, h: usize, rgb: [*]const [3]f32, prior: [*]const f32, ids: [*]const u32, fit: [*]const f32, mode: u8, out: [*]f32, stats: *[2]usize) [*:0]const u8 {
    if (mode > 2) return "InvalidParameter";
    const n = std.math.mul(usize, w, h) catch return "Overflow";
    const result = @import("relief").reconstruction.correspondence.solve(w, h, rgb[0..n], prior[0..n], ids[0..n], fit[0..n], @enumFromInt(mode), out[0..n]) catch |err| return @errorName(err);
    stats.* = .{ result.supported, result.links };
    return "ok";
}

export fn relief_material(w: usize, h: usize, rgb: [*]const [3]f32, input: [*]const f32, fix: u8, filter: u8, out: [*][3]f32, mask: [*]f32, stats: *[4]f32) [*:0]const u8 {
    const n = std.math.mul(usize, w, h) catch return "Overflow";
    const r = @import("relief").reconstruction.material.solve(std.heap.page_allocator, w, h, rgb[0..n], input[0..n], fix != 0, filter != 0, out[0..n], mask[0..n]) catch |err| return @errorName(err);
    stats.* = .{ @floatFromInt(r.repaired), r.frequency[0], r.frequency[1], r.amplitude };
    return "ok";
}
