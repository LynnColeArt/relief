# G5 • Persistent surface boundaries

A short-range depth correction restores sharp cuts while preserving the broad ordering of the [G4 single-scale fit](geometry-lab.md) on our original probes. The biggest improvement in precision came from limiting steep gradients outside supported cuts. Requiring recurring boundaries contributed a smaller precision gain at the expense of recall. Recurrence alone cannot establish a physical depth discontinuity.

## Method

Use the native label images at long sides 256, 384 and 512. Bring labels to the 512 grid with nearest-neighbor sampling and compare adjacent labels within each scale. For each horizontal or vertical neighbor pair, count how many scales have a crossing on that axis within a 5 × 5 neighborhood. IDs never need to agree between segmentations. This tolerates displacement, but unrelated edges can coincide in busy texture.

Let B be the G4 single-scale fit, S the surface proposal and D the forward differences on valid pixel pairs. Accept a jump where |DS| exceeds .08 and at least two scales agree on a crossing. Set the target gradient T to DS clipped to ±.30 at accepted jumps. Elsewhere use DB clipped to ±.035. Solve for a correction u minimizing

    ||D u − (T − D B)||² + ||u||² / 9

The DCT-II diagonalizes this screened Poisson system with reflecting boundaries. The correction has zero mean before display clipping and a nominal three-pixel range. The result is B + u clipped to [0,1]. The gradient targets are soft. The solve cannot guarantee preservation of every pairwise order. Both monochrome and spectral PNGs encode the same distance field.

## Synthetic controls

Reuse G4's seven nonflat fixtures and eight ordered comparisons per fixture. Count a predicted cut when adjacent normalized depths differ by more than .08. Match the same axis within one pixel. Signed matches also require the right depth direction. Edge measures are means over fixtures. The threshold used to evaluate edges also informed the algorithm. These are development results.

| Fit | Correct / 56 | Reversed | Recall | Precision | Signed recall | Signed precision |
|---|---:|---:|---:|---:|---:|---:|
| Single | 54 | 0 | .222 | .436 | .159 | .318 |
| Protected | 48 | 7 | .964 | .530 | .927 | .502 |
| Local jumps, no gradient limit | 54 | 0 | .971 | .539 | .927 | .505 |
| Bounded, no recurrence requirement | 54 | 0 | .969 | .926 | .924 | .884 |
| Bounded, two scales | 54 | 0 | .967 | .930 | .923 | .888 |
| Bounded, three scales | 54 | 0 | .959 | .946 | .915 | .902 |

[All trials](boundaries/boundary.csv) include the original joint fit and its unbounded variants with zero, two and three required scales (all, persistent, strict). The bounded fit leaves two basket comparisons unresolved. The flat print with identical basket RGB still elicits seven false orders. Signed precision below unsigned precision shows that a correct location can still have the wrong foreground owner.

On [20 additional S2 variants](boundaries/stress.csv) including JPEG, gray, changed materials and displaced geometry, bounded recall and precision fell to .848 and .828. The 14 variants with probes gave 103/112 correct, one reversal in the grayscale corridor and eight unresolved. Single got 104/112 with one reversal, protected 95/112 with eleven. Requiring all three scales raised precision to .845 at .820 recall. The other six variants have edge truth only. These are transformations of related scenes.

## Spectral contrast and long-range order

For each nonflat fixture draw 50,000 ordered pixel pairs with seed 1701. Keep pairs at least 32 pixels apart where the first is nearer by more than .10 in reference distance. Score the saved grayscale map at margin .02. Average equally over fixtures. For spectral contrast, measure mean Euclidean distance between adjacent RGB samples (channels in [0,1]) at exact reference cuts and separately outside a two-pixel dilation of same-axis cuts. This is a display metric, not a perceptual color distance.

| Fit | Distant orders correct | Reversed | RGB jump at cuts | Interior RGB change |
|---|---:|---:|---:|---:|
| Single | .934 | .041 | .106 | .0197 |
| Protected | .952 | .032 | .567 | .0193 |
| Local | .945 | .034 | .422 | .0196 |
| Bounded | .950 | .031 | .423 | .0150 |

[Per-scene measurements](boundaries/spectral.csv) show roughly four times the single fit's color separation at cuts while interiors become quieter. The protected fit remains strongest on mean jump magnitude. Residual halos are visible near the bust silhouette. Its base shadow still appears in depth.

## External diffusion check

Use the same [four PNGs](geometry/inputs.sha256), SD 1.5 depth ControlNet protocol, prompts and seeds (1701 and 6019) as G4. Each of five arms gets eight outputs. Relief remains non-neural. These scores describe the external sampler's response to the maps. [Per-generation scores](boundaries/diffusion.csv)

| Condition | Layout | Fine edges | Texture correlation |
|---|---:|---:|---:|
| Local mono | .504 | .373 | .576 |
| Local spectral | .477 | .393 | .615 |
| Bounded mono | .496 | .368 | .510 |
| Bounded spectral | .470 | .409 | .609 |
| Bounded spectral without recurrence | .473 | .415 | .609 |

The two bounded spectral variants are close. There is no demonstrated advantage from recurrence in this small generation test. Texture correlation measures where detail is concentrated. Signed detail correlation remains near zero. Individual markings can drift, and the field and basket still gain invented textures. The natural next test is matching the two surface owners on each side of a cut across scales.

## Reproduce

Run the [CLI](../README.md) with `--mode joint` for bounded.png and bounded_spectral.png. Use G4's environment and photo names for the bench. The stress run adds synthetic controls. The last command uses the isolated ComfyUI server with RUN as its input directory. Omit --server for offline scoring of existing generations.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
zig build comfy -Doptimize=ReleaseFast
python3 bench/boundary_lab.py INPUT RUN
python3 bench/boundary_lab.py INPUT RUN --stress
python3 bench/boundary_score.py RUN
python3 bench/geometry_diffusion.py RUN --server http://127.0.0.1:8194 \
  --arms local local-spectral bounded bounded-spectral ungated-spectral
python3 -m unittest discover -s bench
python3 -m unittest test_relief_photo
```
