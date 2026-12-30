# G30–G33 · Skyline registration

For the original field photograph, the best placement came from combining the photo with its shaded spectral guide in external image-to-image generation. Depth alone still moved the mountains. The source trace itself was considerably more stable than the generated imagery. All Relief estimators remain non-neural. No production defaults changed.

## G30 · Exposure changes

Use one 1280 × 960 original. Apply each perturbation separately to display RGB, clip, quantize to bytes and resize to 512 × 384. No other exposure is available to the estimator. These are simulated sensitivity tests. They do not include changing real cast shadows or viewpoint.

[Normalize](../bench/skyline.py) each column by its 95th percentile smoothed across columns at σ 20. Fit a bounded power curve that maps the median of the top quarter toward .75 before a .85 gain. An early version interpreted a constant sky as evidence for a contrast increase and missed all synthetic layered cases. After seeing this, we disabled the power correction on nearly uniform upper quarters. This is development data.

| Input | G28 found ridge | Connected mean absolute error, px | Mean movement from original, px |
|---|---|---:|---:|
| Original | Yes | 3.09 | 0 |
| Gain .55 | No | 3.09 | .033 |
| Left to right gain .55–1.05 | No | 3.09 | .025 |
| Power 1.65 | No | 3.09 | .051 |
| Gain 1.2 with clipping | Yes | 2.91 | .611 |
| Haze proxy .65 RGB + .28 | Yes | 3.36 | .398 |
| Reversed gain gradient | No | 3.09 | .004 |

[Registration rows](skyline/registration.csv) include the intermediate normalized G28 comparator. Error uses eleven approximate hand marks from [G29](channels.md). Movement averages absolute vertical displacement across all 512 columns. A small displacement can still preserve an incorrect contour.

## G31 · Connected paths

Use the G28 texture onset to bound a search above the foreground. Sum clipped, scale-weighted falling gradients at σ 1, 3 and 6. Dynamic programming maximizes total evidence less .15 per row of vertical travel and permits one row of change per column. Reject weak or out-of-band paths. The original landmark error went from 6.18 px to 5.75 with normalization alone and 3.09 with the connected path. The marks were available during development. The solver does not read them.

- [Synthetic controls](skyline/synthetic.csv) detected all 24 ordinary and all 24 dimmed ridges. The connected path paid a precision cost on these clean curves, about 1.11 px error versus .13 for normalized independent peaks. All inverted and missing-ridge controls were rejected. All 24 bright snow-like ridges were missed because the detector expects a darker mountain below the sky.
- [Indoor tests](skyline/indoor.csv) used 21 Middlebury scenes under three real illuminations. The connected rule falsely triggered once, on Midd1 under light 1. A detected boundary provides insufficient evidence of scene type.

## G32 · What the generator followed

[First sweep](../bench/skyline_lab.py) tested a nearly flat sky with a ramp through the mountain face. At fixed noise we compared monochrome, retained local chroma, ControlNet strength 1.45 and a negative prompt listing buildings. The last two interventions were separate spectral variants. Visual inspection showed crops extending into the sky in some samples and a cliff extending to the upper frame in another. Strength alone did not solve placement.

## G33 · Keep sky shading and test the source contribution

The [shaded guide](../bench/skyline_shading.py) keeps G28 sky shading and substitutes the connected trace. It uses byte-rounded local relief and retains the previous foreground trace where available. This is a close comparison with G29, with small quantization differences. Five daylight seeds were 1701, 6019, 23887, 40111 and 59833. The first three also ran with dim, side and gamma inputs. The 81 new external samples comprise 29 ramp tests, 24 shaded tests and 28 paired image-to-image tests. Five previous generations are reused for comparison.

For the [paired experiment](../bench/skyline_source.py), encode the corresponding lighting variant as the initial latent with denoise .54. Use the same source, prompt, seed, 20 steps, Euler sampler and CFG 7 on both sides. Only the guided member gets the shaded spectral depth control at strength 1. Neither member has a building-specific negative prompt. The original photograph supplies considerable structure.

| Condition | Runs | Approx. placement error, px | Shape error after vertical centering, px | Edge alignment |
|---|---:|---:|---:|---:|
| Previous G29 spectral, daylight | 5 | 74 | 17 | .31 |
| Shaded spectral, daylight | 5 | 95 | 21 | .50 |
| Shaded spectral with negative prompt, daylight | 5 | 96 | 21 | .58 |
| Shaded mono, daylight | 5 | 98 | 18 | .47 |
| Shaded spectral, four lighting conditions | 14 | 95 | 17 | .47 |
| Source only, four lighting conditions | 14 | 10 | 8 | .40 |
| Source and shaded spectral, four lighting conditions | 14 | 4 | 4 | .77 |

[Visual readings](skyline/marks.csv) estimate the visible terrain against sky at five columns from half-size contact sheets. Clouds, foliage, multiple ridges and faint distant hills make the choice subjective. Readings were unblinded, with several pixels of uncertainty. Compare against linear interpolation of G29 marks. Shape error removes each image's mean signed offset. The [independent pixel score](../bench/skyline_report.py) compares oriented edges in an 18 px radius band around the original ridge at σ 2 and four-pixel tolerance. It also rewards nearby cloud and field edges. It cannot certify mountain identity. See [per-image results](skyline/placement.csv).

I saw clear roof-like structures in two previous daylight samples and none in the 14 shaded spectral or 14 source-plus-guide samples. The source-only controls also showed no obvious buildings. Removing buildings cannot be attributed to negative prompting. New trees, altered crops and changed mountain texture remain visible. The subject is one landscape. Test new locations and independent annotations before recommending a default.

## Reproduce

Use the [G29 environment](channels.md), originals and prior results. Point the isolated ComfyUI input directory at RUN. The field runner expects the original 4:3 image. The skyline_lab and skyline_shading commands can also export controls offline by omitting those options.

```sh
RUN=zig-out/g30/run
PHOTO=zig-out/g/input/field.png
SERVER=http://127.0.0.1:8194
mkdir -p "$RUN"
python bench/skyline_lab.py "$PHOTO" "$RUN" --server "$SERVER"
python bench/skyline_checks.py "$PHOTO" zig-out/physical "$RUN"
python bench/skyline_shading.py "$RUN" --server "$SERVER"
python bench/skyline_source.py "$RUN" --server "$SERVER"
python bench/skyline_report.py zig-out/g26/run "$RUN" docs/skyline/marks.csv
```

Revisit the manual marks for any changed outputs. Files ending in gray and shade are the shaded monochrome and spectral guides. Files ending in mono and color are the ramp experiment.
