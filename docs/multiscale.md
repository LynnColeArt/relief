# Multiscale facial relief

Use the [ComfyUI workflow](../comfy/multiscale.json) on a matte portrait with
a smooth backdrop. Portrait supplies coverage and a depth prior. Surface
Ownership fits pieces of that prior with shading strength 0.25. Multiscale
refines their interior. The first output is white-near grayscale. The second
is a Spectral preview. Existing workflows keep their previous behavior.

## Model

Call `relief.reconstruction.multiscale.solve` with linear RGB, distance
(zero near), subject coverage and separate output. Values are in [0,1].
The estimator assumes orthography, nearly uniform albedo and a single
distant light. It uses square-root luminance as an approximate shading cue.
A normalized recursive low pass of the masked distance supplies the base.
Pixels with coverage below 0.5 retain their input distance.

For image-right and image-down slopes p and q, measured in units of the
short side, n = normalize(p,q,1). On a sparse interior grid fit

    I ≈ b + g max(0, n · L),    L = (u,v,1),    g > 0

to smoothed intensity. Compete by Pearson correlation after eliminating
ambient b and gain g. The grid includes frontal and 16 azimuths at each of
four tangent slants (0.25, 0.5, 1, 2). A supplied light bypasses direction
search. Fewer than 16 samples, r below 0.2 or gain below 0.005 returns the
input. Correlation measures agreement with the prior, not geometric accuracy.

Hold the winning fit fixed. Use 12 nonlinear updates per spacing, at 4, 2
and 1 pixel by default. On the lit side the derivative with respect to p
is nz (u − nx n·L), likewise for q. Multiply by the signed prediction
residual clipped to ±0.5 in diffuse units. Apply the centered divergence
to descend the robust loss. Only complete foreground stencils contribute.
After each coarse level smooth the displacement from the base and keep
55% to suppress alternating modes and excessive amplitude. Level zero
returns the smoothed control. Memory is linear in image area.

## Development benchmark

312 previously examined 512² FLAME renders of 92 identities. Run the native
bridge on the original RGB alone. For scoring, rerasterize the identity mesh
and verify rounded depth pixel-for-pixel against the original 8-bit label.
The automatic mask and light fit never see the mesh. The same cohort informed
the damping choice, so these are development measurements.

Median per-view Pearson r and face detail RMS error follow. Detail is the
signed residual after Gaussian smoothing at the specified pixel sigma.
Whole-head depth uses the full visible mask. The legacy column uses 8-bit
truth and a 16-pixel interior margin, as in the previous benchmark.

| Method | Whole depth | Legacy σ4 | Face σ4 | Face σ2 | Face σ4 RMS (mm) |
|---|---:|---:|---:|---:|---:|
| Joint ownership | .723 | .002 | .028 | .006 | 2.528 |
| Masked smoothing | .795 | −.030 | .023 | .013 | .609 |
| Pixel scale only | .795 | .003 | .141 | .241 | .595 |
| Three scales, fixed left (−0.5,0,1) | .797 | .073 | .275 | .268 | .582 |
| Three scales, competing lights | .797 | .079 | .291 | .301 | .578 |

The face metric restricts the interior to visible canonical coordinates
|x| < 55, −65 < y < 45 and z > 15 mm, excluding points within four pixels
of a slope magnitude ≥2. This deliberately excludes many occlusion edges.
Error uses the renderer's 480 mm depth span with no per-view rescaling.
This convention does not give metric scale on photographs. Median true
σ4 signal RMS is 0.624 mm. The old piecewise fit exaggerated discontinuities.
Smoothing accounts for most of the error reduction and broad shape gain.

Relative to one scale, three scales increased face σ4 correlation in 291
views. Mean paired gain +0.131 (95% identity bootstrap +0.121 to +0.141).
Against fixed left the gain was +0.025 (+0.013 to +0.038). The original
light is upper left in every view. Its estimated median absolute azimuth
error was 45°. View v01 (−30° yaw) had median r 0.040 with 10/31 negative,
versus 0.322 with 0/39 negative for v02 (+30°). A wrong slope sign remains
a material risk.

A separate stress test relit the 50 frontal meshes from four cardinal
directions at tangent slant 0.7, rerunning the entire pipeline. Of 200
cases, 150 recovered the exact grid azimuth, 48 missed by one 22.5° step
and two returned no usable azimuth. Median face σ4 r increased from
0.073 with fixed left to 0.261 with automatic light selection (160 wins).
These renders share identities, material and camera. The tests cannot
establish skin texture recovery, robustness on photographs or downstream
ControlNet fidelity.

## Reproduce

Run at repository root with NumPy, SciPy, Pillow and the original head
renderer environment including Numba. HEADS contains the renderer, model
and data. AUDIT contains geometry/review.jsonl.

```sh
zig build comfy -Doptimize=ReleaseFast
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/multiscale_heads.py "$HEADS" "$AUDIT" heads.csv --relight
python3 bench/multiscale_stats.py heads.csv
```

The statistics script resamples whole identities 10,000 times and retains
each identity's original view count.
