# Frequency-separated reconstruction

[Portrait → B3 → Multiscale](../comfy/bands.json) is the experimental
ComfyUI workflow. Set ownership shading to 0.25, reassignment to four
sweeps, transport to zero and correspondence to off. Feed the portrait
mask and ownership depth into ReliefMultiscale with levels 3 and bands
separated. The original workflow and C entry point keep the original
pixel-scale solver. Rebuild the Python node and shared library together.

The decision to separate ownership from detail follows the
[ownership experiments](ownership-experiments.md). This test asks whether
a dedicated differential solve recovers signed small features after the
ownership solver has finished. All comparisons use the same input image.

## Operator

Reuse the [masked multiscale base and lighting search](multiscale.md).
The old updates at spacings four and two produce the intermediate field.
Replace the last pixel-scale update with two stages.

1. Smooth the intermediate distance with two applications of the
   mask-normalized recursive filter (radius parameter 2, normalize once
   after both applications). The middle mode returns here.
2. Freeze the Lambertian derivative on this field. At lit, complete
   foreground stencils let d = n·L and a = n_z (L_xy − n_xy d).
   Compute the observed diffuse residual (I − ambient)/gain − d,
   clamp to ±0.75 and subtract its normalized recursive low pass at
   radius 3. Clip the resulting detail e to ±0.35.

For pixel displacement u and centered differences D, solve approximately

    minimize  ½ Σ (a·D u − e)² + 0.05 Σ u²

Start at zero. Take ten explicit descent steps using the negative
adjoint of the centered stencil, with step 0.85/(‖L‖²+0.1). Add u divided
by the short side to the middle field. Invalid stencils carry zero flux.
Keep exterior values unchanged. Failed light estimation returns the
original input depth. The separation uses overlapping spatial filters,
with no claim of orthogonal bands. Damping suppresses the unobservable
directions of a single directional derivative. The fine pass adds three
f32 values of scratch per pixel beyond the existing multiscale buffers.

## Geometry results

Mean over the same 312 development renders of 92 identities. The mask
is image-estimated. Mesh projection, region and σ2 metrics follow B3.
The σ4 correlation measures the residual after a broader blur. Equivalent
millimeters use the renderer scale. Zero predicts zero σ2 residual only.

| Method | Global r | Face σ4 r | Face σ2 r | σ2 RMSE (mm) | Beats zero |
|---|---:|---:|---:|---:|---:|
| Zero detail | — | — | — | .21816 | — |
| B3 alone | .73444 | .05956 | .01585 | 1.34383 | 17 |
| Original multiscale on old joint cut | .79206 | .26927 | .28692 | .20817 | 239 |
| B3 + masked smoothing | .79281 | .04793 | .02987 | .21539 | 215 |
| B3 + original multiscale | .79442 | .29354 | .30434 | .20587 | 254 |
| B3 + middle only | .79543 | .26697 | .23766 | .20835 | 276 |
| B3 + separated | .79546 | .28966 | .34269 | .20136 | 284 |
| B6 + separated | .79469 | .29224 | .34204 | .20130 | 279 |

B3 separated improved fine correlation over B3 original in 263 views.
The mean increase was .03835 (paired 95% interval .03321 to .04333).
The σ4 change was −.00388 (−.00841 to +.00047). Mean σ2 RMSE fell
.00451 mm against original and .01680 mm against zero (−.01867 to
−.01491). The existing multiscale solver already beat zero on average.
The original B3–B6 ownership comparisons omitted that refinement.

View v01 (−30° yaw) remains weaker with mean σ2 r .199 and 22/31
wins over zero, against .401 and 38/39 at +30°. Intervals resample
identities 10,000 times. These are exploratory results on reused data.
The mesh and its tessellation define the target, not real skin microgeometry.

## Stress test and photographs

Relight the 50 frontal views in four cardinal directions at slant tangent
0.7. Repeat with multiplicative ±15% reflectance stripes of horizontal
period 12 px. Each pair shares geometry and light. The zero residual
control scores .23424 mm on both sets.

| B3 separated | Mean σ2 r | Mean error | Median error | Wins over zero |
|---|---:|---:|---:|---:|
| Uniform material | .3140 | .25833 | .21960 | 167/200 |
| Striped material | .2356 | .23120 | .22226 | 169/200 |

Large failures dominate the uniform-material mean. A diagnostic rerun
used the renderer silhouette **only for the final multiscale pass**.
Mean error fell to .22197 and maximum error from 2.029 to .287 mm,
but wins fell to 127/200. On stripes that substitution left the worst
1.919 mm fallback unchanged. The oracle is excluded from primary results.
The lower mean for stripes does not establish texture robustness.

For all 284 references the resize diagnostic used the portrait prior
and estimated mask on both routes, unlike the B6 scene-prior benchmark.
B3 refined 172 full-resolution inputs and returned the prior on 112.
Mean resize MAE changed from .016739 to .016620 with separation.
B6 separated reached .015904. These are stability measures only.

The private review sheet separately uses a scene prior and all-ones
mask for six mixed scenes and the portrait pipeline for three portraits.
Beard texture survives in the residual. The pallet scene loses distinct
layers, and one portrait, the glass, computer and facade fall back to
input depth. Prefer opt-in trials on isolated, matte subjects. Evaluate
masks and rejection cases before changing any production defaults.

## Reproduction

Use the same environment and hosts as [multiscale](multiscale.md).
Run each pair of main benchmarks with the same option. Omit --lean
for the B6 path in a separate output folder. The stress run always uses
B3. Pair annotations are the private three portraits then six scene
examples from the reference gallery.

```sh
zig build comfy -Doptimize=ReleaseFast
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/bands.py heads "$HEADS" "$AUDIT" "$OUT/heads.csv" --lean
python3 bench/bands.py refs "$ROOT" "$BASELINE" "$OUT/refs.csv" --lean
python3 bench/boundary_stats.py "$OUT"
python3 bench/bands_stress.py "$HEADS" "$OUT/heads.csv" "$OUT/stress.csv"
python3 bench/bands_gallery.py "$ROOT" "$BASELINE/pairs.csv" "$OUT"
```
