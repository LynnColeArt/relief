const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const relief = b.addModule("relief", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    const test_step = b.step("test", "Test the library and corrugation experiment");
    const experiment = b.createModule(.{
        .root_source_file = b.path("experiments/corrugation.zig"),
        .target = target,
        .optimize = optimize,
    });
    const unit_tests = b.addTest(.{ .root_module = relief });
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);

    // The standalone experiment writes its numeric report to stderr.
    const report = std.Build.Step.Run.create(b, "Run corrugation experiment");
    report.addArtifactArg(b.addTest(.{ .root_module = experiment }));
    report.stdio = .inherit;
    test_step.dependOn(&report.step);

    const preview = b.addExecutable(.{
        .name = "preview",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/preview.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "relief", .module = relief }},
        }),
    });
    const run = b.addRunArtifact(preview);
    run.setCwd(b.path("."));
    run.stdio = .inherit;
    b.step("preview", "Render the sailboat and depth previews under zig-out").dependOn(&run.step);
}
