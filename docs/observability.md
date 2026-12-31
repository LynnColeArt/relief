# G66–G69 · Which surface details survive generation?

At roughly 512 px, the generator responds to tiny map changes, but the location and contrast of the resulting texture are hard to predict. Keep the full Natural Image signal for surface work. Test bandwidth choices separately for each downstream generator. These experiments leave the Relief solver and production defaults unchanged.

## G66 · Sensitivity, alignment and repetition

The [octave sweep](observability/octaves.csv) starts from G26 layers smoothed at σ 3 px for the library, sculpture and basket, and the G65 continuous chart for the field. We reserve 6% headroom at each end. We split native Natural Image relief into radial DCT-II bands at the generation resolution and add one band at a time at 0.025 RMS before clipping. Spectral controls use the native palette with luma preserved from the same quantized depth. Compare each render to its own broad-only baseline with the same prompt, seed and encoding.

For each output luma difference, measure its standard deviation over the frame, then isolate the injected octave. Project this filtered change onto the added pattern and its horizontal and vertical slopes. **Aligned share** is the fraction of same-band change energy explained by that fit. It allows contrast inversion and shading. It cannot tell us the fraction of original pixels faithfully reproduced. Compare to the 95th percentile over circular shifts moving at least a quarter frame on either axis. This is a spatial reference, not an independent significance test. The CSV also gives signed correlation and aligned RMS after subtracting the median shifted energy fraction.

Medians across four photographs and two seeds per encoding. Parentheses count fits exceeding the shifted reference out of eight. The last two columns show median [cross-seed prediction](observability/repeat.csv) across scenes, fitting signed coefficients on one seed and testing on the other, averaged both ways. Negative values mean predicting zero change did better.

| Wavelength | Mono aligned | Spectral aligned | Mono cross-seed | Spectral cross-seed |
|---|---:|---:|---:|---:|
| 2–4 px | 0.006% (2) | 0.006% (3) | −0.007% | 0.002% |
| 4–8 px | 0.060% (5) | 0.037% (4) | −0.002% | −0.011% |
| 8–16 px | 0.69% (8) | 1.26% (7) | −0.19% | 0.39% |
| 16–32 px | 3.42% (7) | 6.52% (7) | 0.85% | 1.06% |
| 32–64 px | 7.55% (7) | 4.96% (7) | 5.50% | −0.85% |

At 2–4 px, median overall change was 1.86% of full scale for mono and 6.39% for spectral despite negligible alignment. Even allowing a ±3 px translation against equally optimized shifted controls, only 5/16 passed at this scale. All 16 passed at 16–32 px, yet the basket scored −6.85% mono and −9.99% spectral across seeds there. The field at 32–64 px scored +22.68% and +21.98%. These are scene-dependent responses.

### Reverse the pattern

On seed 23887, add and subtract all five bands together at 0.01 RMS each. Measure half the difference using both [randomized patterns](observability/random.csv) and [Natural Image patterns](observability/paired.csv). These runs have a different dose and allow interactions between bands. Compare like with like. Median aligned shares across four photos follow.

| Wavelength | Random mono | Random spectral | Natural mono | Natural spectral |
|---|---:|---:|---:|---:|
| 2–4 px | 0.003% | 0.003% | 0.004% | 0.009% |
| 4–8 px | 0.004% | 0.006% | 0.12% | 0.052% |
| 8–16 px | 6.84% | 4.43% | 10.55% | 7.00% |
| 16–32 px | 46.17% | 37.05% | 21.82% | 13.70% |
| 32–64 px | 37.67% | 39.99% | 14.71% | 13.87% |

The random probe removes the original alignment between markings and boundaries. Below 8 px only 2/16 random comparisons cleared the shifted reference. Both encodings can carry a strong 16–32 px pattern even without photographic structure.

## G67 · Can we trust the input detail?

[240 material controls](observability/material.csv) combine five periods, four angles, three light directions and four materials. A flat print reproduces exactly the first shaded view of a Lambertian corrugation. A log-chroma gate retained 100% of both neutral signals and a median 33% of both colored signals in that view. It discarded genuine painted relief as readily as printed imitation.

Reversing illumination changed neutral physical relief by 0.196 RMS in native output units and left the fixed print unchanged. Median correlation with known physical height flipped from −0.990 to +0.989. The print has zero physical relief, so its CSV correlation is with the imitated shape. Relighting can expose ambiguity here. A single identical view cannot resolve it.

## G68 · Redistribute a fixed detail budget

Compare an unweighted sum of the five native bands with gains 0.10, 0.22, 0.55, 1.00 and 0.72, chosen after the library pilot. The latter also weights broad curvature, coherence and mild chroma caution. Both use soft limiting and recentering at 0.025 RMS before clipping. This tests the combined rule. It cannot attribute effects to individual weights.

In the [maps](observability/fusion.csv), median 2–4 px RMS fell from 0.0121 to 0.0023 and 16–32 px RMS rose from 0.0102 to 0.0167. The adaptive 16–32 px band still correlated 0.984 with native relief. [Mixed-band response](observability/response.csv) measures association within each octave because all bands change together.

## G69 · Does the generated image resemble its source?

[Source fidelity](observability/fidelity.csv) averages 12 scene and seed combinations per row. Broad and fine are oriented edge F1 scores using the strongest tenth of edges at σ 5 and 0.9 px with tolerances of 8 and 2 px. Fine scoring excludes the strongest 30% of broad source gradients. Texture compares placement of local log high-pass energy. Signed measures high-pass brightness correlation. These last two scores distinguish where texture appears from whether individual markings match.

| Control | Broad | Fine | Texture | Signed |
|---|---:|---:|---:|---:|
| Mono broad only | .421 | .294 | .401 | .003 |
| Mono uniform | .527 | .381 | .491 | .021 |
| Mono adaptive | .527 | .380 | .506 | .016 |
| Spectral broad only | .438 | .294 | .302 | .002 |
| Spectral uniform | .504 | .402 | .528 | .017 |
| Spectral adaptive | .481 | .390 | .497 | .015 |

Mean fine F1 by scene, each averaged over three seeds.

| Scene | Mono base | Uniform | Adaptive | Spectral base | Uniform | Adaptive |
|---|---:|---:|---:|---:|---:|---:|
| Library | .251 | .247 | .230 | .236 | .277 | .233 |
| Basket | .167 | .293 | .260 | .157 | .419 | .330 |
| Sculpture | .384 | .485 | .498 | .364 | .429 | .506 |
| Field | .375 | .497 | .531 | .420 | .482 | .491 |

Visual check on basket seed 23887 shows why edge scores alone are insufficient. The uniform spectral render has a recognizable handle and rows of weave, but the grass becomes red and orange stippling. The uniform monochrome render extends basket-like lines into the grass. Neither is a faithful rendering of the background.

Adaptive improved fine edges on the sculpture and field in both encodings but lost ground on the library and basket. On seed 23887 alone, adaptive beat uniform on mean fine edges (.391 vs .382 mono and .388 vs .366 spectral) while losing texture correlation in both. The ranking depends on the sample. Keep uniform as the comparison point. Low isolated transfer below 8 px does not justify deleting those bands from a mixed control. A direct omission test with all larger bands held fixed would isolate their contribution.

## Reproduction

Use the original four PNGs in `zig-out/g/input`, G26 layers in `zig-out/g26/run` and the [G65 field chart](coordinates.md) in `zig-out/g62/run`. Start with an empty G66 output directory. Completed batches are reused on restart. Use the bench Python environment and an isolated ComfyUI with `v1-5-pruned-emaonly.safetensors` and `control_v11f1p_sd15_depth_fp16.safetensors`.

```sh
zig build comfy -Doptimize=ReleaseFast
mkdir -p zig-out/g66/run zig-out/g66/stats
python "$COMFYUI/main.py" --listen 127.0.0.1 --port 8194 \
  --input-directory "$PWD/zig-out/g66/run" --output-directory "$PWD/zig-out/g66/results" \
  --disable-all-custom-nodes --disable-auto-launch
```

In a second shell at the repository root run

```sh
url=http://127.0.0.1:8194
python bench/observable.py zig-out --server "$url"
python bench/observable_material.py zig-out/g66/stats/material.csv
python bench/observable_random.py zig-out --server "$url"
python bench/observable_random.py zig-out --server "$url" --photographic
python bench/observable_fusion.py zig-out --server "$url"
python bench/observable_score.py zig-out/g66
python bench/observable_repeat.py zig-out/g66
python bench/observable_transfer.py zig-out
python bench/observable_view.py zig-out
python -m unittest discover -s bench
```

Open `zig-out/g66/index.html`. The 36 workflows use empty latents, the scene prompts in `bench/geometry_diffusion.py`, 20 Euler steps, CFG 7 and depth strength 1. Only control maps enter the generator alongside text. The audit checks the 184 saved outputs against their workflow input and seed. All 48 spectral echoes matched their PNGs exactly. The 48 grayscale echoes were one code darker with black fixed. Scores use the submitted controls. This check concerns saved copies, not the internal model tensors.

The sweep uses seeds 1701 and 6019 for 96 renders. The paired probes use 23887 for 32. The combined controls add 48 renders and eight new baseline outputs for 23887. The library pilot influenced the bandwidth choice. With one checkpoint, one sampling recipe and four scenes, these are descriptive results. A useful next test is to change resolution while keeping the same scene and physical pattern size, then vary the map contrast separately.
