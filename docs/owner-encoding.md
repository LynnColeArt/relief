# G6–G9 • Surface ownership and spectral conditioning

The strongest composition result in this small comparison came from local ownership with a signed jump check and luma-preserving color. For the strongest mean fine-edge alignment, the original spectral map still leads. Both exports remain available. No production solver or node defaults changed.

## G6 • Matching two sides

Start with the [G5 bounded fit](persistent-boundaries.md) and its 256, 384 and 512 label maps. Test an adjacent pair with an absolute surface jump above .08 on the 512 grid. Sample two pixels farther out on each side. Require distinct fine labels and distinct labels at one or more coarser resolutions. On each side compute Dice overlap between the region containing that point at full and reduced resolution, after nearest-neighbor alignment. The whole-region test requires .25 overlap on both sides. The local variant requires .60 on a 5 × 5 stencil with stride two. IDs need no common numbering. This measures consistent partitions. It cannot establish physical identity from RGB alone.

For an exact pair hit, ground-truth owner IDs must differ across the adjacent pixels and remain unchanged at the two outer samples. This tests whether the accepted location actually straddles two stable owners. It does not assign semantic IDs or check a custom name for every owner. Pool hits and accepted jumps over the seven nonflat core fixtures. [Counts](ownership/owners.csv)

| Requirement | Accepted jumps | Exact pair hits | Cut recall | Cut precision |
|---|---:|---:|---:|---:|
| Nearby crossing (G5) | 14,094 | 86.9% | 96.7% | 93.0% |
| Whole region | 10,657 | 90.4% | 86.7% | 94.4% |
| Local overlap | 11,806 | 90.7% | 94.6% | 94.7% |
| Local plus sign check | 11,344 | 91.5% | 93.1% | 94.8% |

Local overlap recovered many cuts lost by whole-region matching. Segmentation can split a distant part of a region without changing which surfaces meet at a local boundary. In photos the sign-checked variant kept 234 jumps on the apples and 1,929 on the bust, compared with 428 and 3,503 under G5. These are adjacent pixel pairs, not object counts. The smooth library tunnel hypothesis supplied no qualifying jumps. Changes there come from encoding alone.

## G7 • What an identical boundary can mean

The [scanline control](../bench/seam_lab.py) gives four scenes exactly the same first view for each seed. A pigment boundary, shadow, two illuminated facets and an occlusion share one intensity step. A second, registered view reveals relative texture displacement. Relighting can move a shadow or reverse facet contrast. Each condition has 64 trials per class. The seam position and registration are given. This is a separate observability test outside single-photo inference.

All 256 baseline trials were classified correctly with five-pixel motion and noise σ .008. With one pixel of travel all 64 shadows became unknown. With no texture all occlusions and material seams became unknown. At σ .035 only eight of 64 occlusions were recognized. With motion locked the material heuristic misclassified all 128 shadows and occlusions as material. In a real pipeline the safe interpretation of an unchanged patch is simply unresolved. [Confusion counts](ownership/seams.csv)

## G8 • Which side is nearer?

Compare the candidate jump sign against the G4 single-scale depth blurred at σ 2. Withhold the jump when differences measured four and nine pixels beyond the pair both contradict it by more than .025. The two samples share a depth estimate. They can reject inconsistent local steps but cannot independently prove direction.

All six arms retained 54 of 56 correct orders with zero reversals. Requiring local overlap and sign agreement raised signed edge precision from .888 to .907 and reduced signed recall from .923 to .895. The flat printed basket still generated seven false orders.

On 20 S2 stress cases, 14 of which have ordering probes, G5 scored 103/112, local plus sign 104/112, and a sign check alone 105/112. Each made one reversal. Signed recall fell from .807 to .711 with local plus sign, while signed precision rose from .785 to .805. Exact owner-pair hits rose from 59.0% to 66.1% among accepted jumps. Treat this as a coverage tradeoff. [Full results](ownership/orders.csv)

## G9 • Put depth in brightness

Let D be the saved white-near map and C the saved spectral RGB map normalized to [0,1]. Subtract display luma Y = .299R + .587G + .114B from each channel of C. Add the resulting chroma to D using the largest common gain in [0,1] keeping all channels in gamut. Full chroma uses this residual directly. Detail takes its high-pass component at Gaussian σ 6. Hybrid adds back a quarter of the low-pass component. All three preserve the grayscale value to [within half an 8-bit level](ownership/luma.csv). This is a display RGB constraint, not a guarantee about a model's internal features.

We ran SD 1.5 depth ControlNet outside Relief using the G4 prompts and settings and seeds 1701, 6019 and 23887. [60 images](ownership/diffusion.csv) test five encodings of exactly the same bounded depth. [24 more](ownership/combined.csv) test the G8 fit in monochrome and full chroma. Each row averages 12 photo-seed pairs. Spread is the mean within-photo population standard deviation of layout alignment over the three seeds. Lower spread indicates more consistent scores, not identical layouts.

| Map | Layout | Spread | Fine edges | Texture correlation |
|---|---:|---:|---:|---:|
| G5 mono | .505 | .076 | .381 | .533 |
| G5 original spectral | .471 | .066 | .410 | .516 |
| G5 full chroma | .527 | .061 | .399 | .499 |
| G5 detail chroma | .525 | .066 | .393 | .524 |
| G5 hybrid | .516 | .066 | .399 | .507 |
| G8 mono | .515 | .070 | .380 | .527 |
| G8 full chroma | .533 | .049 | .394 | .499 |

G5 full chroma beat G5 mono on fine edges in eight of 12 pairs. G8 full chroma did so in four, despite its higher mean. The benefit varies with scene and seed. Signed high-pass correlation stayed at or below .024 on average. Spectral color can change the generated material, including red vegetation around the apples. These trials do not demonstrate faithful markings or generalization across diffusion models.

## Reproduce

Use the [G5 environment and inputs](persistent-boundaries.md). G5 is the output directory from boundary_lab.py. Set an isolated ComfyUI input directory to RUN. Omit --server for offline rescoring with existing generations. Only the external consumer uses neural networks.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
zig build comfy -Doptimize=ReleaseFast
python3 bench/owner_lab.py INPUT OWNERS
python3 bench/seam_lab.py OWNERS
python3 bench/encoding_lab.py G5 RUN --server http://127.0.0.1:8194
python3 bench/owner_encoding.py OWNERS RUN --server http://127.0.0.1:8194
python3 relief_photo.py INPUT/library.png out/library --mode joint
python3 -m unittest discover -s bench
python3 -m unittest test_relief_photo
```

Compare owned_luma.png for layout, bounded_luma.png for a compromise and bounded_spectral.png for strong edge alignment. The CLI keeps the monochrome and original spectral outputs.
