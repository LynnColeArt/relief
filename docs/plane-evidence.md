# G10–G13 · When can we call a surface flat?

A second view eliminated all seven false orders on the synthetic print while leaving the 3D fixture unchanged. The [experiment](../bench/plane_lab.py) tests one hypothesis about the whole frame. A single raised piece can invalidate it. Keep this out of the default pipeline.

## G10 · Identical left views

The two S0 baskets have byte-identical RGB. Their [G8](owner-encoding.md) maps must therefore agree. Seven of eight signed probe margins exceed .02 on both. The rim margin of .01939 leaves it unresolved. Disabling boundary jumps alone cannot fix a mistaken broad shape.

Render a rectified right view by shifting visible pixels left by round(4 + span × (1 − distance)) pixels. Keep the closest sample at collisions and linearly fill empty scanline intervals. This simplified warp cannot reveal hidden textures. Only the renderer sees truth. The test receives RGB, the original estimate, and an indication that a translating baseline is available. A four-pixel crop shift alone supplies no such evidence. An incorrectly declared baseline can flatten a real scene.

[Track](../bench/plane_evidence.py) up to 1,500 corners forward and back. Require vertical and return errors below .6 px and at least 40 tracks spanning eight of 16 cells. A plane candidate requires median disparity ≥1 px and 95th percentile absolute deviation from it ≤.6 px. Apply the G13 veto below. Replace accepted maps with their median to remove relative orders. This choice preserves an arbitrary offset and does not estimate absolute range. All other decisions preserve the input.

| Input | Print false orders | 3D correct | 3D reversed | Changed 3D pixels |
|---|---:|---:|---:|---:|
| Single or no verified baseline | 7 | 7 | 0 | 0 |
| Verified synthetic pair | 0 | 7 | 0 | 0 |

[Margins](plane/twins.csv) agree across spans 1, 2, 4, 8, 12 and 24, clean and with second-view Gaussian noise σ 6 in byte units. Seed 17 is reused. All prints have the same displacement, so these are repeated controls. At span 12 the clean print's residual was .0011 px versus 11.00 px on the shaped basket. The sign of the rim remains unresolved by the plane test.

A separate [stereo readout](plane/disparity.csv) used OpenCV SGBM, a reflected 96-pixel search margin and medians over 7 × 7 windows with at least 25 valid samples. At a diagnostic threshold of .5 px the clean 8 and 12 spans got **8/8**, including the rim. At 12 with noise only six cleared threshold. At 24 the clean handle and overlap lost coverage. These disparities were never inserted into the retained map.

[Original photographs](plane/originals.csv) have no measured side views. The single-view path left each estimate untouched. The apple PNG also matched the saved G8 monochrome export byte for byte. Recomputing the bust differed from the older export by one level at one pixel. A translated copy simulates photographing a print of each picture and tests only that control.

## G11 · Fixed-seed color strength

[Run](../bench/chroma_lab.py) G8 controls through the external SD 1.5 depth ControlNet with G9 prompts and seeds 1701, 6019 and 23887. The middle setting averages the quantized mono and full RGB controls, then rounds. Maximum luma deviations were .746 and .499 of one byte level for half and full. Relief inference stays non-neural.

| 12 pairs per arm | Layout ↑ | Within-scene spread ↓ | Fine edges ↑ | Texture ↑ | Chroma error ↓ |
|---|---:|---:|---:|---:|---:|
| Mono | .515 | .070 | .380 | .527 | .106 |
| Half | .532 | .066 | .388 | .480 | .113 |
| Full | .533 | .049 | .394 | .499 | .114 |

[Composition](plane/composition.csv) uses the G9 scorer. [Chroma error](plane/appearance.csv) averages absolute differences between source and resized generation after subtracting display luma from RGB at each pixel. It also penalizes spatial drift. Full chroma improved layout and fine edges over mono on all three apple seeds. It increased apple chroma error on all three. Halving chroma did little for overall color accuracy. The sample is small and signed detail correlation remained below .025 on average.

## G12 · Six additional Middlebury scenes

Use illumination 1, exposure 2, views 1 and 5 from the existing physical data. All six retained G8. Compare white-near maps and separate SGBM disparity to disp1 divided by three. Exclude the left 96 columns and require positive reference and stereo disparity. Mean [Spearman correlation](plane/photos.csv) across scenes was .598 for G8 and .917 for stereo with mean coverage .910. This favors matchable regions. Wood1 scored .251 versus .973. The plane test alone cannot improve a nonflat map. These six are additional to the four primary photos and may have appeared in earlier physical experiments.

## G13 · A small object on a print

Raise a disk centered on each near probe by eight disparity pixels. Test radii 8, 16, 32 and 64. The first view is unchanged. Count mistaken whole-frame collapses in [32 cases per condition](plane/pieces.csv).

| Rule | Clean | Noisy |
|---|---:|---:|
| Sparse tracks alone | 28 | 29 |
| Veto if any 7 × 7 mean absolute RGB error exceeds 14 | 13 | 12 |
| Adaptive local veto | 1 | 2 |
| Require adaptive acceptance from both directions | 1 | 1 |

Align the side view by median shift. Average signed RGB differences over full 7 × 7 windows. Subtract each channel's median and divide by max(.25, 1.4826 × median absolute deviation). Veto the entire collapse when any absolute standardized residual exceeds seven. These are development thresholds. The opposite direction mirrors the rendering axis and uses seed 29. It rescued the noisy handle. Both directions missed the radius-eight rim disk. In that case the original rim margin was already below threshold. Retaining the input prevents erasure but does not assign the right depths elsewhere on the print.

**Next experiment.** Test a local plane plus explicit unknown regions under subpixel shifts, occlusions and illumination changes. Use physical pairs of a print and the corresponding object with measured camera motion. Score false relief on the printed area separately from retention on the protrusion.

## Reproduce

Use the G8 environment, four originals, Middlebury 2006 archives and a built Relief node. Point the isolated ComfyUI input directory at RUN. Omit the server argument to rescore saved generations.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python bench/plane_lab.py INPUT PHYSICAL OUT
python bench/chroma_lab.py OWNERS RUN --server http://127.0.0.1:8194
python -m unittest discover -s bench
python -m unittest test_relief_photo
```
