# Portrait depth prototype

Use `reconstruction.portrait.solve(allocator, w, h, rgb, options, distance, coverage, relief, support)`
with contiguous linear RGB triples and four separate row-major f32 planes.
Distance is relative (0 near, 1 far). Coverage is subject opacity. Relief and
directional support retain the natural solver's units and meaning. Support
does not measure depth accuracy. All reconstruction runs in Zig on CPU.

The automatic matte estimates the cost of reaching the upper background
through smoothed color transitions. Keep the upper corners and upper sides
clear. Hair, busy backgrounds and subjects touching those borders can
break this assumption. Supply an aligned mask in [0,1] via `options.mask`
to bypass segmentation. Inspect coverage even when status is `estimated`.
Reject `no_boundary` and review `uncertain_boundary` before export.

A smoothed chamfer distance inside the silhouette drives a rounded cross
section with radius 20% of the shorter side. A bounded signed displacement
from local shading adds texture. Set detail to zero to isolate the shape
prior. This prior rounds any silhouette, including hair and clothing.
It cannot determine head orientation or the position of a nose by itself.

## ComfyUI

Build with `zig build comfy -Doptimize=ReleaseFast`. Install the complete
ComfyUI-Relief directory under custom_nodes and restart ComfyUI. Load
[portrait.json](../comfy/portrait.json), select a portrait in Load Image,
and run. Connect a white-subject mask if needed. Depth is white near.
The Spectral output is a display preview. The experimental training format
uses a separate RGB encoding with nearness, signed detail and curvature.
Its latter two channels use local relief gated by subject coverage.

## Held-out diagnostic

Use the [heads audit](portrait.md) to prepare HEADS and OUT. From the
repository root run the following with NumPy, SciPy and Pillow installed.

```sh
python3 bench/portrait/volume.py zig-out/ComfyUI-Relief/librelief_comfy.so "$HEADS" "$OUT" test.csv --split test
python3 bench/portrait/photos.py "$PHOTO_ROOT" "$NEW_PILOT_DIR" --portrait --pilot
```

On 312 shortlisted source renders across 92 test identities, median
within-head Pearson correlation against projected RGB8 red-channel
nearness was 0.329 for raw local relief, 0.708 for the rounded silhouette
and 0.713 with shading. Median mask IoU was 0.972. The truth mask is used
only for scoring. The audit uses a learned landmark detector for selection.
Generated counterparts have no verified geometry and are excluded here.

To test interior detail, subtract a Gaussian blur (sigma 4 pixels at
512) from both prediction and reference and exclude a 16-pixel boundary
band in the reference mask. Median residual correlation went from -0.009
to 0.006 with shading. This measures the whole interior against quantized
depth. It cannot certify individual features. The test partition has now
informed development decisions. Reserve fresh identities for final validation.

## Before training

1. Evaluate nose protrusion, eye socket depth, lip contour and jaw orientation
   against floating-point mesh projections across pose and lighting.
2. Fit a pose-aware head surface in Zig, initially using supplied landmarks.
   Compare against the silhouette baseline with identical masks. Evaluate
   automatic landmark placement separately if fully automatic use is required.
3. Compare SDXL outputs at fixed prompts, seeds and strengths with control
   disabled, silhouette depth, refined depth and renderer depth. Score pose
   and feature placement separately from appearance. Use a compatible depth
   checkpoint for grayscale and a dedicated pilot for custom RGB conditioning.
4. Verify training permissions and split by subject before exporting a new
   version of the corpus. Keep proxy targets separate from renderer truth.
