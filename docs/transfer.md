# G22–G25 · Uncertainty and single-image relief

The camera experiments use synthetic side views. The map experiments take one original photograph at a time. They have no access to another frame, an object mask, reference depth or generation results. Relief remains non-neural. Only the external generation evaluation uses a diffusion model.

## G22 · What persists?

Replay the [G21](active-view.md) 29 textures with displacement 0, .5, 1, 2, 4, 6 or 8 pixels, three noise draws and a bank of 16 possible positive displacements in half-pixel steps. [Remember](../bench/persistent_views.py) each registered observation by action. A missing view contributes nothing and repeated submissions of the same action do not increase the evidence. Retain the costs even after a test contradicts an offset. G21 checks both support and veto before reporting a raised surface. A flat call requires the tested offsets to have been rejected. Unresolved cases remain unknown.

Take a unit step right, a unit step down and a double step up-left. On exactly this sequence the last view alone resolved 357/609 cases, including three flat controls. Memory resolved 386, including 21 flats. Neither made a wrong binary call on these controls. This does not establish performance below half a pixel or in real captures.

## G23 · Information gain and cost

Compare at most three observations with a six-unit total travel budget. An action is one of eight directions at one of four distances, always measured from the central reference. Costs are additive step lengths with no charge for returning. The fixed policy tries right, down and up-left at lengths 1, 2 and 3. Each policy stops when resolved. The planners also stop when no feasible gain remains.

For N remaining states including the plane, model each visible offset as separately distinguishable. Group the other U states, including the plane, into a single outcome. Under a uniform prior the predicted bits are log₂(N) − U log₂(U) / N. The visibility test uses G21's predicted separation of ten RGB levels. Repeated textures, occlusion and failed registration can violate this approximation.

| Policy | Correct / 609 | Unknown | Views | Travel |
|---|---:|---:|---:|---:|
| Fixed | 430 | 179 | 1,292 | 2,260 |
| Maximum gain | 469 | 140 | 641 | 1,705 |
| Gain per travel unit | 418 | 191 | 871 | 1,388 |

[Decisions](transfer/memory.csv) include failed and zero-view attempts. Action i has angle 45 × (i mod 8) clockwise from right and travel 1 + floor(i / 8). No state errors appeared in this limited bank. Seeds and surfaces repeat across comparisons.

## G24 · Transfer to a single photograph

A flipped light or mirrored input cannot provide new observations of the scene. Use disagreement to limit how strongly detail enters the map. The [estimator](../bench/transfer_maps.py) compares the G8 signed ownership result against three related fits.

- Reverse Natural's lighting direction while keeping the surface proposal and scene deviation.
- Use pooled scale evidence in place of the single-scale deviation.
- Reconstruct the horizontally mirrored source and align its result back.

Decompose each fit into low, middle and fine bands with Gaussian σ 9 and 2 at the 512-pixel working scale. Keep the original low band. For each other band B and alternative A compute local signed agreement

    clip((2 G(AB) + ε) / (G(A²+B²) + ε), 0, 1)

where G smooths at σ 3 and ε = (1/255)². Use the smallest agreement across alternatives, retaining 25–100% of the band. A uniform comparison matches each attenuated band's energy before recombination and clipping. [Map diagnostics](transfer/maps.csv) remeasure the exported method's floating-point fields after recombination. The bright areas on the risk map indicate low agreement on at least one band. This measures reconstruction instability, not the probability of a depth error.

The full spectral control carries the monochrome map in display luma as in [G9](owner-encoding.md). A separate gated control attenuates only its chroma with the lesser of the two weights. The original spectral palette is also saved for inspection. The palette alone was not used as a generation arm here.

## G25 · Directional structure

The local test weakened meaningful texture in the basket weave and hair. In an exploratory follow-up, compute a smoothed structure tensor from the original monochrome depth gradient. Use the eigenvalue difference divided by the regularized trace to interpolate from the adaptive result back toward the baseline at aligned ridges. This uses the saved 8-bit inputs. Choose regions for descriptive scoring only. Directional structure also occurs in paint and shadows.

| Fine detail RMS in 8-bit levels | G8 | Adaptive | Uniform | Orientation protected |
|---|---:|---:|---:|---:|
| Basket weave | 5.62 | 4.38 | 4.93 | 5.23 |
| Grass by basket | 5.62 | 5.20 | 4.94 | 5.25 |
| Sculpture hair | 2.94 | 2.41 | 2.81 | 2.70 |
| Library vault | 3.46 | 2.96 | 2.94 | 3.28 |
| Corn | 5.57 | 1.46 | 2.23 | 2.34 |

[Baseline and controls](transfer/regions.csv) and [orientation follow-up](transfer/oriented.csv) measure RMS after removing a σ 2 blur. This metric treats useful detail and texture noise alike. The method preserved much of the basket's weave but also left most of the grass and cast-shadow detail.

## What the maps establish

Use 8-bit outputs throughout the [geometry checks](../bench/transfer_checks.py). The four primary photographs have no measured depth here. Regional detail and stability cannot certify their shape.

| Test | G8 | Adaptive | Uniform | Orientation protected |
|---|---:|---:|---:|---:|
| Synthetic cut precision | .9475 | .9634 | .9496 | .9491 |
| Synthetic cut recall | .9306 | .9145 | .9239 | .9277 |
| Fine detail change after JPEG 85 × 1,000 | 1.91 | 1.73 | 1.69 | 1.82 |
| Mean rank correlation on six stereo references | .5649 | .5646 | .5647 | .5649 |
| Correct local orders, all eligible pairs | 57.11% | 57.29% | 57.20% | 56.94% |
| Reversed local orders, all eligible pairs | 26.82% | 25.67% | 25.81% | 26.47% |

- [S0 fixtures](transfer/controls.csv) retained 54 of 56 orders without reversals for every variant. All seven false print orders survived. An identical first view still cannot resolve that ambiguity. Cut values average the seven nonflat fixtures.
- [JPEG sensitivity](transfer/jpeg.csv) measures the absolute change in the fine band after recomputing from JPEG quality 85. On all four G8 outputs the least stable quartile of the disagreement test changed more than the most stable quartile. Uniform attenuation gave slightly lower mean change than local attenuation. Less change alone can reward blur.
- [Middlebury](transfer/geometry.csv) uses one left RGB view for inference, with all positive reference disparities used for rank scoring. The [local comparison](transfer/probes.csv) pools 243,200 overlapping horizontal and vertical pairs eight pixels apart, with positive references differing by at least one disparity pixel. Abstain within one predicted display level. Reversal reduction partly came from abstention. The least stable quarter still carried useful order information. This is a sensitivity indicator, not a calibrated probability of correctness.

## Paired generation protocol

Use the [G11](plane-evidence.md) prompts and isolated SD 1.5 depth ControlNet setup. Hold seeds 1701, 6019 and 23887 fixed across all conditions. Compare G8, adaptive, uniform and orientation-protected maps in monochrome and luma-preserving spectral color. The ninth input is adaptive depth with locally reduced chroma. That gives 108 generations, including 24 from the exploratory orientation follow-up. All baselines were rerun. The follow-up was motivated by the patch measurements, so treat this whole comparison as development data.

## What survived generation?

The [paired summary](transfer/summary.csv) averages 12 scene-seed pairs per arm. The [scorer](../bench/diffusion_score.py) compares each generation with the source at two edge scales. Fine scoring excludes the strongest 30% of broad source gradients. Higher alignment is better. Spread is the mean within-photo standard deviation of layout across seeds. Wins compare each pair with G8 in the same encoding.

| Control | Layout | Spread | Fine edges | Layout wins | Fine wins |
|---|---:|---:|---:|---:|---:|
| G8 mono | .515 | .070 | .380 | — | — |
| Adaptive mono | .508 | .069 | .262 | 2 | 0 |
| Uniform mono | .527 | .053 | .280 | 7 | 3 |
| Orientation protected mono | .529 | .073 | .330 | 8 | 4 |
| G8 spectral | .533 | .049 | .394 | — | — |
| Adaptive spectral | .516 | .047 | .315 | 2 | 4 |
| Uniform spectral | .535 | .051 | .343 | 2 | 2 |
| Orientation protected spectral | .528 | .060 | .386 | 6 | 7 |
| Adaptive with reduced chroma | .470 | .055 | .294 | 3 | 1 |

All spectral controls reproduced their paired monochrome luma within half an 8-bit level. The generator still responded to the color differences. The uniform spectral mean layout advantage came from the field and won only two pairs overall.

- **Basket.** Protecting directional detail raised spectral fine alignment from .425 to .443 on average and won all three seeds. Layout held at .552 to .553. Texture correlation fell from .155 to .120. Red vegetation remained visible around the basket at seed 1701 with G8, adaptive and reduced chroma.
- **Library.** Orientation protection lifted mono layout from .414 to .421 while fine alignment slipped from .274 to .270. Spectral changes were tiny. The experiment supplies no new perspective constraints.
- **Bust.** G8 mono kept the best fine score (.461) and G8 spectral the best layout (.733). Orientation protection came close to both.
- **Field.** Adaptive spectral improved mean layout from .447 to .490 while fine alignment collapsed from .454 to .162. At seed 6019 crops filled the frame where G8 kept sky and mountains. Even protected spectral fell to .397 on fine edges. Inspect the horizon before trusting a layout score.

Keep G8 as the single-image reference in this series. Export disagreement for inspection or to suggest where a second observation would help. Automatic attenuation discards evidence that the generator uses. The next test should separate long silhouette boundaries from repeated directional texture on held-out scenes and check the survival of named regions such as the skyline. Three seeds on four development photographs cannot establish generalization.

## Reproduction

Use the [G8 environment and ownership outputs](owner-encoding.md), G11 physical fixtures and the four originals named apples.png, bust.png, field.png and library.png. Run from the repository root. For generation, use RUN as the isolated ComfyUI input directory and set SERVER to its local HTTP URL.

```sh
zig build comfy -Doptimize=ReleaseFast
INPUT=zig-out/g/input
OUT=zig-out/g22
RUN=$OUT/run
mkdir -p "$RUN"
python bench/persistent_view_lab.py zig-out/g8 "$OUT"
python bench/transfer_checks.py "$INPUT" zig-out/physical "$OUT/final"
python bench/transfer_lab.py "$INPUT" "$RUN" --server "$SERVER"
python bench/transfer_regions.py "$RUN"
python bench/oriented_lab.py "$RUN" --server "$SERVER"
python bench/transfer_summary.py "$RUN"
python -m unittest discover -s bench
python -m unittest test_relief_photo
```

For maps alone replace the first server option and URL with `--maps-only`, omit both from the orientation command and skip the summary. To reuse existing generations replace both server options and URLs with `--rescore`.
