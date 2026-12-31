# G70–G73 · How much detail reaches the generator?

The transition follows the **output grid** closely in this SD 1.5 depth workflow. At both sizes a randomized control has little signed response below 8 output pixels. Doubling the sampling density brings previously weak 4–8 px scene detail into a useful range. The gain in spatial response is real. The generator still invents content.

## G70 · Keep the pattern fixed and double its sampling density

We reuse the [G66](observability.md) sign pairs on the four original photographs. The 512-side frames are 512×384 (library and field), 512×432 (basket) and 408×512 (bust). Double both dimensions by zero-padding orthonormal DCT-II coefficients and multiplying the inverse by two to preserve amplitude. No extra source detail enters this test. We generate spectral maps after sampling, preserving quantized depth luma. Across the 4–8 px comparisons the measured pattern correlation between grids exceeds 0.9989, including encoding and quantization.

For each scene, sign, encoding and grid, apply the same text prompt and one depth map to an empty latent. Use seed 23887 and compare the two signs **within** a grid. Noise fields differ across resolutions. The five bands each have 0.01 target RMS, reversed together. We measure half the difference in generated luma. The [aligned share](resolution/scaling.csv) measures the energy fraction of that difference in the selected octave explained by its depth pattern and two slopes. It permits inversion. Neither the score nor its increase measures the percentage of original markings recovered.

Median aligned share across scenes for the photographic probe follows. Each row tracks the same scene features.

| At 512 | At 1024 | Mono 512 | Mono 1024 | Spectral 512 | Spectral 1024 |
|---|---|---:|---:|---:|---:|
| 2–4 px | 4–8 px | 0.004% | 0.016% | 0.009% | 0.023% |
| 4–8 px | 8–16 px | 0.120% | 20.57% | 0.052% | 20.70% |
| 8–16 px | 16–32 px | 10.55% | 33.38% | 7.00% | 41.71% |
| 16–32 px | 32–64 px | 21.82% | 29.95% | 13.70% | 31.32% |
| 32–64 px | 64–128 px | 14.71% | 22.74% | 13.87% | 20.13% |

The randomized probe at 4–8 original pixels rises from 0.0045% to 12.70% mono and from 0.0064% to 13.29% spectral. At double resolution all eight randomized and all eight photographic comparisons at this wavelength beat the 95th percentile for spatially shifted probes. The next finer random band clears it in zero of eight.

### Look for a transition without octave boundaries

We split the random probe into [one-pixel intervals](resolution/curve.csv) and compute **signed correlation** directly from corresponding DCT coefficients, without a slope fit. These numbers use the same output wavelengths in each column. They compare different portions of the same underlying scene spectrum. Each row is a median over four scenes.

| Output wavelength | Mono 512 | Mono 1024 | Spectral 512 | Spectral 1024 |
|---|---:|---:|---:|---:|
| 6–7 px | −.006 | .004 | −.001 | .006 |
| 7–8 px | .015 | .007 | .013 | .008 |
| 8–9 px | .035 | .050 | .044 | .057 |
| 9–10 px | .113 | .146 | .083 | .162 |
| 10–11 px | .127 | .290 | .127 | .304 |
| 12–13 px | .312 | .551 | .290 | .539 |
| 15–16 px | .395 | .713 | .300 | .660 |

This looks like a gradual rise. The response above the transition also changes with resolution. These runs cannot identify which model stage causes it. The probe uses equal energy per octave, and the rising edge coincides with a change in spectral power density. The within-pattern doubling test helps control for that.

### Does that improve a full generation?

Alongside the probe, compare the G68 uniform mix at 512, the same continuous map sampled at 1024, and a fresh Natural Image extraction on the 1024 photograph. The last two use the same doubly sampled broad prior. The fresh extraction retains the 16 px radius and uses 2–64 output pixel wavelengths, changing the scene scale of the filter. It tests the whole extraction recipe. The generator never sees the photograph.

[Source fidelity](resolution/fidelity.csv) uses the G66 oriented edge and texture metrics. The primary comparison scores every render at the same 512 reference grid by area reduction. The secondary 1024 comparison uses bicubic enlargement for the 512 render. The latter includes interpolation effects. Corr4, corr8, corr16 and corr32 measure direct signed brightness correlation with the original photograph in octaves on that larger grid.

Mean fine-edge F1 across the two encodings, scored at 512.

| Scene | 512 original | 1024 same map | 1024 fresh extraction |
|---|---:|---:|---:|
| Library | .265 | .360 | .352 |
| Basket | .368 | .444 | .436 |
| Sculpture | .437 | .328 | .203 |
| Landscape | .425 | .307 | .211 |
| All | .374 | .360 | .300 |

The 1024 same-map run improves signed correlation with the actual photograph at 8–16 output pixels from .022 to .215 mono and .019 to .198 spectral on the 1024 grid. On that grid fine F1 also rises from .308 to .428 mono and .269 to .321 spectral. Yet on the common 512 grid broad F1 falls from .533 to .487. Fine F1 there rises slightly in mono (.382 to .393) and drops in spectral (.366 to .327). The strongest losses involve different scenes by encoding. Field mono drops from .440 to .215 and bust spectral drops from .365 to .160.

Visually the 1024 spectral library has convincing books and arches but loses the display case. The spectral basket has woven rows and extra fruit scattered through straw. The sculpture gains a rough wall behind it. The landscape trades mountains for rolling green hills. Improved spatial response does not guarantee scene identity.

## G71 · Omit one octave at 512

Subtract one DCT band of the actual soft-limited G68 detail before clipping and quantization. Keep all other coefficients fixed without redistributing power. The table averages four scenes and two encodings. Texture measures the correlation of local high-pass energy placement.

| Removed | Broad F1 | Fine F1 | Texture |
|---|---:|---:|---:|
| Nothing | .533 | .374 | .471 |
| 2–4 px | .530 | .374 | .468 |
| 4–8 px | .538 | .362 | .445 |
| 8–16 px | .467 | .282 | .395 |
| 16–32 px | .445 | .261 | .257 |
| 32–64 px | .511 | .354 | .311 |
| 2–8 px | .536 | .357 | .444 |

The largest loss follows removing 16–32 px. Even though 4–8 px patterns are hard to reproduce directly at 512, deleting them can affect larger-scale texture placement. This design cannot disentangle reduced input power from frequency-specific effects.

## G72 · Give surfaces separate bandwidths

Attenuate sub-8 px detail where fine energy dominates and luminance gradients lack a coherent direction. Compare this local rule with a constant mean gain per surface from Relief's existing native ownership tree. [Fixed patches](resolution/regions.csv) are used only for evaluation. Local and pooled gains respectively average .37 and .37 in grass, .78 and .74 in wicker, .43 and .52 in corn and .99 and .98 on marble. These gains describe depth modulation, not the output texture.

Local and pooled fine F1 reach .366 and .364, between full removal (.357) and retention (.374). Pooled wicker F1 is .375 versus .368 with full detail. Neither treatment consistently improves the full scene. The local rule cuts the proportion of depth-order violations from 1.50% to 1.21%, pooled to 1.22%. These are disagreements with the broad prior over horizontal and vertical pairs 16 pixels apart with a prior gap of at least .05. A tie counts as a violation. This is an ordering safeguard, not ground truth.

## G73 · Carry texture density at larger wavelengths

Replace the lower two octaves with the 16–64 px components of their local RMS envelope (Gaussian σ 3). Compare with the envelope reflected across both axes. For each variant project out its component parallel to the retained 16–64 px detail and scale to the omitted RMS. This preserves total detail variance before clipping. It deliberately loses fine phase.

| Representation | Broad F1 | Fine F1 | Texture | Order violations |
|---|---:|---:|---:|---:|
| Original | .533 | .374 | .471 | 1.50% |
| Removed | .536 | .357 | .444 | 1.12% |
| Aligned envelope | .538 | .359 | .440 | 1.79% |
| Reflected envelope | .481 | .373 | .268 | 1.53% |

Correct placement helps texture correlation relative to reflection but barely matches removal and increases order violations. Keep the native detail mix as the reference. The next test should hold the 512 composition fixed while increasing the resolution of the detail pass, with explicit checks on the skyline, basket background and bust silhouette.
## Reproduction and scope

Use the G66 environment, models, four PNGs, G26 layers and G65 field chart described in [the previous report](observability.md). Keep G66 seed 23887 controls and renders in `zig-out/g66/run`. Start a fresh G70 directory. The scripts skip complete output groups, so use a clean directory for a changed experiment.

```sh
zig build comfy -Doptimize=ReleaseFast
mkdir -p zig-out/g70/run
python "$COMFYUI/main.py" --listen 127.0.0.1 --port 8194 \
  --input-directory "$PWD/zig-out/g70/run" --output-directory "$PWD/zig-out/g70/results" \
  --disable-all-custom-nodes --disable-auto-launch
```

In another shell at the repository root run

```sh
url=http://127.0.0.1:8194
python bench/resolution_lab.py zig-out --server "$url"
python bench/bandwidth_lab.py zig-out --server "$url"
python bench/bandwidth_lab.py zig-out --owners --server "$url"
python bench/resolution_score.py zig-out
python bench/resolution_view.py zig-out
python -m unittest discover -s bench
```

Open `zig-out/g70/index.html`. The run adds 128 generations across 32 workflows. These comprise 32 high-resolution sign probes, 16 full-map high-resolution renders and 80 comparisons at 512. The 40 reused G66 generations include 32 sign probes and eight uniform controls. The G70 audit verifies graph inputs, sampler settings, seed, dimensions, results and saved map echoes. The sampler uses SD 1.5, depth ControlNet strength 1, 20 Euler steps and CFG 7. The monochrome and spectral maps are both tested with this same depth model.

Four photos, one generator and one seed per size limit generalization. Check whether the measured gains survive multiple seeds, especially on the landscape, before changing defaults. All Relief calculations remain non-neural. ComfyUI is an external evaluation target.
