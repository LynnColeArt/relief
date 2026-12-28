# Persistent surface memory

## Seven successive generations

The [transport lab](appearance-transport.md) supplied clean observations at multiple poses. This run starts with one clean composite of photographic cloth and stone textures on controlled geometry. Subsequent observations are the chain's own generated images. No destination RGB enters sampling. The evaluation renderer uses the original materials separately. No RGB restoration follows diffusion.

Each chain goes through a first cover, reveal, partial stone exit with the writing completely offscreen, second cover, reveal at a new bend, third cover and final reveal. Frames 2 and 7 have identical geometry. Visible face pixels fall from about 16,000 to 612, 1,201 and 887 on successive covers. The final return lets us measure drift independently of viewpoint. The face is mostly hidden during cover, never completely hidden. The partially cropped stone remains trackable even when the writing vanishes.

Each seed stays fixed within a chain. Paired runs use 1701, 6019 and 23887 with the previous 448 × 512 SD 1.5 depth ControlNet protocol, Euler, 20 steps, CFG 7 and denoise .45. There are six seven-frame runs per seed and a separate five-frame fork per seed, totaling 141 sampled frames. These are three repeats of one synthetic arrangement, with no temporal model. Reusing noise reduces one source of variation.

## Memory policy

Each target material point projects into earlier views. A read requires all contributing interpolation taps on the same surface. Unseen points use the surface mean or gray if the entire layer is missing. The experiment retains a short frame history. It does not implement bounded long-term storage.

* Previous only reads the immediately preceding generated view.
* Newest first searches backward until a point is visible. A visible generated pixel can displace a better observation, including when it was originally a fill.
* Original priority anchors detail wherever supported by the initial image. It keeps 35% of the smoothed difference from the newest available observation (σ 8, normalized within each owner). Generated frames supply points outside the initial view. The plain branch uses an all-white noise mask. The protected branch uses the previous high-contrast latent mask.
* Estimated pose uses the same original-priority policy but derives motion and owners from 8-bit depth controls.
* Confidence further reduces protection near source boundaries, for heavily cropped stones and for generated-only evidence. It uses a distance ramp from 2 to 8 pixels and a stone area factor capped at 85% of original area. This is a heuristic, not calibrated uncertainty.
* Generated reference forks the newest-first branch at frame 2. It discards all older RGB, gives that generated reveal priority and runs five further generations. The reference already inherited errors. The comparison tests persistence of one generated observation.

## Automatic coordinates and subpixel refinement

Depth thresholds separate background, sheet and stone. Sheet center comes from visible extents. A least-squares circle fit uses calibrated depth units, the known sheet center depth and the cylindrical arc model. A quadratic depth fit estimates the stone center. A 5° rotation search aligns its visible outline against the initial outline. A robust nonlinear fit then refines rotation and translation. We use the observed ownership masks. No pose labels or future RGB are supplied to the tracker. This model assumes separated depth ranges, a cylindrical sheet with visible extrema and a roughly paraboloidal rigid foreground. It does not discover arbitrary object classes.

| Coordinate check | Coarse within 1 px | Refined within 1 px |
|---|---:|---:|
| Sheet, sequence | 85.6% | 100.0% |
| Stone, sequence | 24.9% | 93.1% |
| Sheet, fractional shifts + noisy depth | 85.4% | 100.0% |
| Stone, fractional shifts + noisy depth | 37.5% | 95.1% |

Each statistic averages frame fractions over shared material points in the current and initial views. Coarse coordinates round the center to pixels and curvature to .001. Six additional perturbed tracks per noise setting include fractional translations and rotations. Noise is one 8-bit depth code RMS before clipping and rounding. These are coordinate trials without further diffusion. Refinement reduced erroneous acceptance of initially unseen stone points from 9.8% to 3.6% on the main sequence. The cropped stone remains a failure case.

As an independent RGB check, SIFT descriptor matching from estimated-pose outputs to the initial image used a .75 nearest-neighbor ratio with no geometry filtering. Exact coordinates score matches within three pixels. The sheet had 2,293 correct of 2,622 accepted matches and the stone 754 of 812. Both surfaces had at least three correct matches on all 21 frames. With previous-frame-only memory this dropped to 12 and 6 frames respectively. Sparse matches are easier to find when the texture is preserved. They do not establish dense RGB-only tracking.

## Results

Scores are signed grayscale high-pass correlations with the withheld clean view at the same pose, using σ 3 subtraction and the visible marking regions from the transport study. They are not percentages or recognition scores. Each entry is a mean across seeds, with face / number shown together.

| Policy | First reveal, frame 2 | Second, frame 5 | Third, frame 7 |
|---|---:|---:|---:|
| Previous only | .022 / .866 | .000 / −.001 | .009 / .014 |
| Newest first | .837 / .860 | .721 / .810 | .658 / .744 |
| Original, no protection | .299 / .166 | .291 / .094 | .282 / .109 |
| Original + mask | .855 / .900 | .851 / .899 | .868 / .898 |
| Estimated pose + mask | .855 / .899 | .851 / .898 | .868 / .897 |
| Estimated + confidence | .855 / .899 | .851 / .898 | .869 / .897 |
| Generated reference | .837 / .860¹ | .787 / .827 | .762 / .744 |

¹ Shared newest-first frame, before the fork.

**Persistence and fidelity differ.** At the same pose, protected original memory gave frame-to-frame correlations of .979 for the face and .997 for the number between frames 2 and 7. With a generated reference these were .920 and .893. The final face correlated .762 with the clean target, up from .658 for newest first. Number fidelity was effectively tied (.7445 versus .7443), with generated-reference scores ranging from .654 to .825. Generated-reference whole-foreground fidelity fell from .591 to .373. In the 1701 sheet, a new pattern grows on the right of the fabric despite the recognizable face. Storing a generated view preserves its errors too.

**Masking is essential here.** The unprotected reference still supplied the right details at initialization. The sampler redrew them. With protection the mean absolute RGB change over the foreground fell from .0715 to .0400 on a unit scale. The confidence variant reduced mean protected weight from .427 to .418 compared to estimated pose, and changed final whole-foreground fidelity from .674 to .681. This is too small a difference across three seeds to claim a general improvement. Both markings sit well inside their surfaces when visible. More challenging tests should include uncertain contours, different poses on every return, changing seeds, new markings and conflicting edits.

## Replay

Use the environment and models in [Fixed-seed diffusion](fixed-diffusion.md) and data from [Appearance transport](appearance-transport.md). Use a fresh run directory with the isolated ComfyUI server pointed at its absolute path as input. Generation resumes by filename. Keep settings fixed for a given folder. The bundled run includes all initialized images, mask PNGs, API graphs, raw frames and origin maps. In origin PNGs 0 means missing, 1 means the original observation and n + 1 means generated frame n. The index tracks the detail source, while broad color can also include recent observations. The workflow samples one pose at a time. Some interrupted client jobs were resumed from completed server PNGs. All 141 sets of inputs were checked by replaying every step and comparing the PNGs and embedded API parameters.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=zig-out/persistence
S=http://127.0.0.1:8194
python3 bench/persistence.py "$D/run" --source zig-out/transport/run/rest-appearance.png --server "$S"
python3 bench/material_tracking.py "$D/run" --server "$S"
python3 bench/material_tracking.py "$D/run" --arm trust --server "$S"
python3 bench/persistence.py "$D/run" --enrolled --server "$S"
python3 bench/persistence_tracking.py "$D"
python3 bench/persistence_tracking.py "$D" --rgb
python3 bench/persistence_score.py "$D" zig-out/transport/run
python3 bench/persistence_audit.py "$D/run"
PYTHONPATH=bench python3 -m unittest test_persistence
```

For the archive use the extracted folder as D and its reference subdirectory as the second argument of persistence_score.py. The scripts are intended for the Relief checkout. No runtime node defaults changed.
