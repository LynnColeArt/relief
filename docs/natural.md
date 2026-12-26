# Natural-image bas-relief

The input is a single, uncalibrated RGB exposure. The output is local
surface relief under assumptions about color, shading and lighting.
No neural network, depth sensor or external weights are involved.
The existing calibrated solver remains a separate control.

## Why the original ramp appeared

A flat white surface at 60° tilt predicts linear intensity 0.5.
The test portrait averaged 0.0834 after resizing. The calibrated model
can explain a dark image with a large surface tilt. Min/max display
then stretches the resulting depth gradient across the gray range.

In a local replay at 256 × 250, the squared Pearson correlation of
displayed depth with horizontal position was 0.70657 for the original
node and 0.000296 for Natural Image. The original settings were sRGB,
azimuth 0°, tilt 60°, smoothing 0.001 and 12 steps. The natural settings
were sRGB, auto, convexity 0.65 and radius 16. This measures a specific
artifact on one image. Ground-truth portrait geometry is unavailable.

## Estimator

Call `reconstruction.natural.solve` with linear RGB triples in [0,1],
an allocator, options and two disjoint f32 output planes. The first
plane is signed, positive toward the viewer. The second is directional
confidence. The report includes the selected angle in radians, mean
linear luminance and anisotropy. Runtime is O(N log(1 + radius)) and
temporary memory is O(N).

1. Normalize luminance Y using its mean m and compute
   log((Y + f)/(m + f)), where f = max(0.04m, 1e-10). Uniform fields
   have zero spatial response at every exposure.
2. Assign conductance to pixel edges from differences of RGB normalized
   by channel sum and differences in log luminance. Large chromatic
   changes or abrupt brightness steps interrupt propagation. This is
   a heuristic for material boundaries. It cannot separate grayscale
   paint from shading in general.
3. At each dyadic scale use two-sided exponential filtering on both
   axes. The difference of opposing recursive means estimates a signed
   directional response. Smooth that response across scanlines. Their
   average supplies the next low-pass signal. Accumulate scale-weighted
   responses and a separate smoothed bright-minus-surround term.
4. Estimate the dominant axis of the weighted second moment of the
   two responses, with a weak upper-left bias. Auto chooses the upper
   half-plane. Auto flipped evaluates the other sign. The image alone
   cannot decide between them. Manual uses the supplied direction.
5. Project the response onto that direction and blend with the
   bright-minus-surround term at weight convexity × (1 − anisotropy²)².
   This suppresses brightness bias on strongly oriented surfaces.
6. Score sensitivity to ±30° light perturbations. For parallel and
   perpendicular responses a and b, the agreement term is
   3a²/(3a² + b² + 0.0001). Combine it with exposure, contrast,
   directional weight and axis support using the square root of their
   product. Confidence is a heuristic score conditional on lighting
   sign. It has no probability calibration.

The node encodes normals from (−∂x h, ∂y h, 1) normalized, using image
coordinates right and down. Display depth uses symmetric clipping at
the 99.5th percentile of |h| with a 0.05 minimum half-range. Heights
across images have no common physical scale.

## Checks and failure cases

Run `zig build test`, `zig build comfy -Doptimize=ReleaseFast` and
`python3 comfy/test_node.py`. The checks cover uniform images, color
boundaries, multiplicative exposure, opposite lighting, calibrated
regressions and four directions of synthetic sinusoidal relief.
For the 24-pixel-period test with known light direction, signed height
correlation ranges from 0.897 to 0.950. Auto can choose the wrong sign
for the same wave. The tests check this ambiguity explicitly by comparing
the opposite directional estimates with convexity set to zero.

Fine printed detail, cast shadows, specularities and textured backgrounds
can still become false geometry. A silhouette supplies no absolute depth
jump. The estimator neither segments objects nor resolves occlusion order.
