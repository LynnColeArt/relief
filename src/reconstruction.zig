//! Orthographic reconstruction and relative bas-relief.
const solver = @import("solver/integrate.zig");
pub const MeasuredNormals = solver.MeasuredNormals;
pub const Anchors = solver.Anchors;
pub const Image = solver.Image;
pub const patches = @import("solver/patches.zig");
pub const dense = @import("solver/dense.zig");
pub const natural = @import("solver/natural.zig");
pub const portrait = @import("solver/portrait.zig");
pub const scene = @import("solver/scene.zig");
pub const facade = @import("solver/facade.zig");
pub const hypotheses = @import("solver/hypotheses.zig");
pub const waves = @import("solver/waves.zig");
pub const design = @import("solver/design.zig");
pub const sampling = @import("solver/sampling.zig");
pub const Problem = solver.Problem;
pub const Stencil = solver.Stencil;
pub const Options = solver.Options;
pub const Summary = solver.Summary;
pub const Requirements = solver.Requirements;
pub const workspaceRequirements = solver.workspaceRequirements;
pub const solveInto = solver.solveInto;
pub const integrateInto = solver.integrateInto;
pub const linearInto = solver.linearInto;
test {
    _ = @import("solver/tests.zig");
    _ = patches;
    _ = dense;
    _ = natural;
    _ = portrait;
    _ = scene;
    _ = facade;
    _ = hypotheses;
    _ = sampling;
    _ = design;
    _ = waves;
}
