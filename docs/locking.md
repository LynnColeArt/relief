# G74–G77 · Can we keep the composition of a 512 render?

Anchoring a second diffusion pass to a 512 generation preserves much of its structure. Independent 1024 generation carries more fine signal. Transferring that signal after generation can create doubled edges even when nearly every broad edge stays in place. These are bench experiments. Relief's solver and shipped nodes are unchanged.

## Design and measurement

Use the original library, basket, sculpture and landscape. For each encoding the anchor is its own generated G68 uniform render at 512. Sample the same continuous depth field on each target grid via orthonormal DCT interpolation. Use white-near monochrome or its luma-preserving spectral counterpart. The 1024 maps match G70 exactly. We keep the SD 1.5 checkpoint, depth ControlNet at strength 1, prompt, Euler schedule, CFG 7 and numerical seed. ComfyUI encodes a bicubic enlargement of the *generated* anchor as the starting latent. Only the anchor and depth maps enter these workflows. The source photograph is used by Relief and for scoring.

* **Retention** measures bidirectional F1 of the strongest oriented edges against the anchor at 512, with Gaussian σ 5 and 8 px tolerance. A score of 1 does not imply identical pixels. Drift is RMS RGB change after smoothing at the same scale.
* **Source layout** uses the same edge metric against the original photo. An anchor can preserve its own mistakes.
* **Fine** compares source and output on the 1024 grid at σ 0.9 and 2 px tolerance, excluding strong broad edges. This is the CSV's fine1024 column. The separate fine column uses the 512 grid.
* **Correlation** is signed, zero-offset luminance correlation with the photo in the 8–16 px wavelength band on the 1024 grid. It requires the right pattern at the right location. Gain is the least-squares coefficient against that pattern. The separate [1536 analysis](locking/grid.csv) uses its own wavelength intervals. Resizing uses area reduction or bicubic enlargement.

The [main scores](locking/scores.csv) have one row per image. Anchor rows carry size 1024 because they belong to that comparison group. They are original 512 images. The first three labs average eight cases at seed 23887. Comparisons across seeds or encodings include different anchors.

## G74 · Start later on the same 20-step schedule

| Method | Retention | RGB drift | Source layout | Fine | Correlation |
|---|---:|---:|---:|---:|---:|
| Anchor | 1.000 | .000 | .533 | .288 | .020 |
| Independent 1024 from noise | .513 | .173 | .487 | .375 | .206 |
| 4 steps | .977 | .022 | .551 | .290 | .035 |
| 8 steps | .939 | .036 | .563 | .291 | .068 |
| 12 steps | .869 | .056 | .559 | .297 | .129 |
| Staged 4 + 4 | .940 | .035 | .556 | .281 | .033 |

Eight steps give the best mean source layout in this sweep. Twelve yield stronger pattern correlation but allow more motion. The scene matters. On the bust, 12 steps give .954 retention and increase fine F1 from .254 to .333. On the library, retention drops to .785 and fine F1 reaches .293, still far from the independent render's .402. On the landscape the same treatment reduces fine F1 from .451 to .334. These scene figures average mono and spectral.

## G75 · Hold back fine bands

The staged pass removes the 2–4, 4–8 and 8–16 px bands of the original 512 detail for steps 12–15. It carries the noisy latent into steps 16–19 with the complete map and no second noise injection. The matched eight-step run uses the complete map throughout. Delaying the detail barely changes retention and cuts correlation from .068 to .033. This test covers one switch time and one frequency split.

## G76 · Constrain detail transfer by surface

Outside ComfyUI, subtract the enlarged anchor luminance from a donor's luminance. Remove a Gaussian average (σ 3 px) of this difference and add the remaining brightness change to the anchor, preserving chroma until gamut clipping. Compare a global filter against normalized filtering confined to each of Relief's native surface regions. Reflecting the labels across both axes provides a misplaced-boundary control.

| Donor and filter | Retention | Source layout | Fine | Correlation |
|---|---:|---:|---:|---:|
| Independent, global | .998 | .531 | .341 | .177 |
| Independent, surface | .997 | .530 | .342 | .159 |
| Independent, reflected | .998 | .530 | .340 | .172 |
| Eight steps, global | .999 | .536 | .295 | .056 |
| Eight steps, surface | .999 | .535 | .299 | .051 |
| Eight steps, reflected | .999 | .536 | .296 | .055 |
| Independent, selective | 1.000 | .534 | .291 | .055 |
| Independent, constant | 1.000 | .533 | .290 | .030 |

The independent donor's global transfer retains about 86% of its mean signed correlation (.177 versus .206). That ratio is not a recovered fraction of surface markings. Inspect the library closely. Bright fine lines from the donor can sit across differently placed beams and shelves. Surface boundaries alone do little better than reflected labels. They constrain filtering but cannot register two surfaces that moved relative to one another.

The [selective follow-up](locking/guided.csv) weights the surface residual using local squared correlation between donor detail and the depth pattern or either slope. The constant control applies the same mean weight everywhere. Selectivity beats that weak control on correlation while giving up most of the donor's detail. Neither method establishes semantic ownership.

## G77 · Eight steps at three resolutions

Each row averages the same 16 cases across four scenes, two encodings and seeds 23887 and 1701. Every refinement starts from the corresponding 512 anchor, never from an intermediate refinement. The final two columns use the same 1024 reference grid for all sizes.

| Long side | Retention | RGB drift | Source layout | Fine | 8–16 px correlation |
|---|---:|---:|---:|---:|---:|
| 512 anchor | 1.000 | .000 | .516 | .330 | .016 |
| 768 | .912 | .041 | .541 | .330 | .045 |
| 1024 | .933 | .035 | .537 | .321 | .058 |
| 1536 | .959 | .027 | .528 | .324 | .059 |

The 1536 runs have mean retention .958 and .961 on the two seeds, with individual cases ranging from .891 to .992. Relative to their own anchors, 14 of 16 improve source layout, 11 improve fine F1 and all 16 improve signed 8–16 px correlation. A few losses outweigh many small gains in fine F1. The mean remains below the 512 reference. The 1536 monochrome landscape at seed 23887 keeps the anchor's cloud positions and rolling hills while softening crop rows. The missing mountains remain missing.

| Encoding | Retention at 1536 | Correlation at 512 | At 1024 | At 1536 |
|---|---:|---:|---:|---:|
| Mono | .959 | .017 | .066 | .063 |
| Spectral | .959 | .015 | .050 | .055 |

On the separate 1536 grid, signed correlation at 9–12 px rises from −.001 for the enlarged anchor to .018 at 1024 and .031 at 1536. At 6–9 px it remains weak (.010 at 1536). Extra sampling helps the smallest measurable patterns a little. There is no clear general advantage for recovering the larger 8–16 px band on the 1024 comparison grid.

**Recommendation.** Keep 1024 with eight steps as the economical comparison point. Use 1536 when holding an already satisfactory composition matters most. Neither is ready as a universal default. The next experiment should align an independent donor to anchor surfaces before transferring detail. Measure doubled edges and lost or invented objects in addition to retention, and reject transfers when the donor and anchor disagree about which surface is visible.

## Reproduction

Use the G66 and G70 environment and inputs. Keep the original sources, G26 layers, G65 field chart, G68 uniform 512 generations for seeds 23887 and 1701, and G70 hiuniform 1024 maps and seed 23887 outputs in their original zig-out directories. A fresh run needs the same SD 1.5 checkpoint and depth ControlNet as G66. The runner resumes complete groups by file name. Start with an empty G74 directory for any changed recipe.

```sh
zig build comfy -Doptimize=ReleaseFast
mkdir -p zig-out/g74/run
python "$COMFYUI/main.py" --listen 127.0.0.1 --port 8194 \
  --input-directory "$PWD/zig-out/g74/run" --output-directory "$PWD/zig-out/g74/results" \
  --disable-all-custom-nodes --disable-auto-launch
```

In another shell at the repository root run

```sh
python bench/locking_lab.py zig-out --server http://127.0.0.1:8194
python bench/locking_score.py zig-out
python bench/locking_detail.py zig-out
python bench/locking_view.py zig-out
python -m unittest discover -s bench
```

Open `zig-out/g74/index.html`. The 48 workflows generate 72 second-pass images. These include 48 eight-step results and 24 alternatives at 1024. We reuse 16 anchors and eight independent 1024 donors. The 64 filtered transfers are pixel operations with no additional sampler calls. The audit checks submitted graph inputs, step boundaries, seeds, dimensions and saved images, plus the anchor files and matched 1024 controls. The viewer includes the 512 reference for both seeds, synchronized magnification and separate scores for composition and source agreement.

These comparisons cover four photographs, a single checkpoint and one depth model. Varying grid dimensions changes the noise field even with the same seed. Comparisons between encodings also change the starting generation. The original photographs have a long side of 1280 pixels. Interpolating them onto the 1536 grid supports common-scale comparisons but cannot validate newly invented subpixel detail.
