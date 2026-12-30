# G26–G29 · Keeping sky and mountains in single-image controls

Keep the [G25](transfer.md) map when the two-layer test abstains. When it fires, try a separate display guide with compressed sky depth and a visible middle layer. For the field, retaining the original local palette preserved a recognizable mountain range better by inspection than recoloring those layers. The ridge moved and some generations added buildings. This is an experimental composition aid. It does not update measured geometry, memory or any production default.

## G26 · Which edges persist?

[Project](../bench/channel_lab.py) the source luma gradients at Gaussian scales 2, 5 and 10 onto the direction of the broadest gradient. Multiply each gradient by its scale. Take the weakest projection, saturate at .04 and smooth at σ 3. A broad step survives while alternating fine stripes cancel. A painted step also survives.

On [21 Middlebury scenes](channels/stereo.csv), use view 1, light 1, exposure 2 for inference. Compare horizontal neighbors with valid reference disparities. Jumps of at least three disparity pixels scored .490 mean visibility versus .193 at equal disparities. The difference held in every scene. Equal disparity is a local control and can occur on nonplanar objects. These are equally weighted scene means. The six G24 references are included.

## G27 · Independent channels

G25 supplies a separate stability channel S from agreement under lighting, scale and reflection changes. It averaged .597 at disparity jumps versus .699 at equal pairs. A real boundary can be visible and unstable at the same time. The evidence channels share a source photograph and need not be statistically independent.

For visible support V, test the local control G25 + V(1−S)(G8−G25). This restores only part of the attenuated detail. [Disputed visible pixels](channels/channels.csv) have V above .5 and S below .5. They cover 8.8% of the field and 8.3% of the basket. Mean stereo rank correlation went from .70968 to .70965. There is no demonstrated gain in depth accuracy.

| Spectral control, three original seeds | G25 layout | Local layout | G25 fine | Local fine |
|---|---:|---:|---:|---:|
| Basket | .553 | .562 | .443 | .440 |
| Field | .430 | .511 | .397 | .466 |
| Library | .402 | .412 | .265 | .267 |
| Bust | .727 | .715 | .440 | .434 |

Local restoration alone left an upside-down landscape above the clouds at seed 23887. Its strong scores illustrate the limitations of aggregate edge alignment.

## G28 · Layer brightness and spectral color

Test an upright, bright, smooth upper region covering at least 85% of the top quarter. Trace sustained texture onset below it across at least 80% of columns. Search above that transition for a separate falling luminance edge across at least 60%. Reject excessive variation in onset height. Interpolate gaps and smooth each trace. This is an explicit scene prior for the 512-pixel working size. A printed photograph could satisfy it.

For local control L, soft sky mask A and soft mask B above the textured foreground, clip L + B(.34 − .24A − .82 blur₆(L)) to [0,1]. This compresses broad variation while retaining local relief. Compare the spectrum derived from that guide with the [palette derived from L](../bench/channel_palette.py), both fitted to the same guide luma within half an 8-bit level. The second version transfers color from a different depth field. Use the monochrome file to read ordering.

[Paired scores](channels/paired.csv) use the G25 external SD 1.5 ControlNet protocol. The first three seeds are 1701, 6019 and 23887. Two more spectral seeds, 40111 and 59833, cover the field and basket. In total 48 new core samples, eight extra samples, five palette tests and one replay used ComfyUI. Several controls coincide on abstention. Repeated inputs are not independent trials. G25 comparisons on the original seeds reuse saved generations. In ComfyUI the saved RGB controls matched the inputs exactly. Grayscale round trips differed by up to one level, also observed for G25.

| Field spectral, five seeds | Upper green ↓ | Ridge support ↑ | Layout ↑ | Fine ↑ |
|---|---:|---:|---:|---:|
| G25 | 49.9% | 54.3% | .435 | .426 |
| Layer brightness and new palette | 2.2% | 59.2% | .376 | .461 |
| Layer brightness and local palette | 3.7% | 29.7% | .300 | .437 |

Upper green counts pixels in the first 180 rows where green exceeds both red and blue by .04. Ridge support counts columns with a luma drop above .08 between seven pixels above and below the interpolated hand marks. Crops, buildings and clouds can score as ridges. Neither diagnostic identifies objects. The retained palette produced visible distant hills or mountains under sky in all five samples by visual inspection, with buildings at 23887 and 59833. Seed 1701 has heavy cloud cover. The new palette often obscured the mountains or replaced them with roofs. The retained palette's lower ridge support and layout score show that the original placement is still unresolved.

In monochrome the three-seed field layout score fell from .451 to .366 and fine alignment rose from .282 to .366. Upper green fell from 77.7% to 5.3%. At 6019 the road, field, ridge and sky were visible in both selected encodings.

## G29 · Failure probes and fallback

- [Synthetic controls](channels/fixtures.csv) found both traces in 24/24 bright layered scenes with mean absolute errors .13 and 4.23 pixels. The test abstained on all inverted, missing-ridge and dim variants, 24 each. The dim scenes were misses.
- [Eleven approximate hand marks per boundary](channels/landmarks.csv) were reserved for scoring. Mean absolute errors were 6.1 and 3.4 pixels on the grayscale diagnostic and unchanged under reflection. The detector missed gains .65 and .8. The exported RGB-derived upper trace scored 6.2 pixels due to different luma rounding.
- None of the 21 indoor stereo controls activated the layer rule. The field is the only positive real landscape here. More outdoor photographs are needed.
- After observing the local basket regression, select the G25 files byte-for-byte on abstention. Only the field activated the guide. The selected basket thus retains .553 layout and .443 fine alignment on the three original spectral seeds. A fresh basket replay at 6019 matched every generated pixel. This preservation follows from reuse. It does not establish an improved basket estimator.

The selected export favors scene content by inspection. Keep the recolored guide as a comparison for edge alignment. The extra seeds were used during exploration. A follow-up should lock the rule and test unseen skies, snow, smooth studio walls and printed landscapes with independently marked horizons.

## Reproduce

Use the [G24–25 environment and saved outputs](transfer.md). Point the isolated ComfyUI input directory at RUN. Relief itself uses no neural model.

```sh
PREV=zig-out/g22/run
RUN=zig-out/g26/run
SERVER=http://127.0.0.1:8194
mkdir -p "$RUN"
python bench/channel_lab.py "$PREV" "$RUN" --server "$SERVER"
python bench/channel_checks.py "$PREV" "$RUN" --physical zig-out/physical
python bench/channel_checks.py "$PREV" "$RUN" --server "$SERVER"
python bench/channel_palette.py "$RUN" --server "$SERVER"
python bench/channel_report.py "$PREV" "$RUN" --replay "$SERVER"
python bench/channel_report.py "$PREV" "$RUN"
```

For maps only run the first Python command without the server option. The selected files end in `-selected.png` and `-selectedcolor.png`. The visible and stable files are diagnostic maps. For saved generations run the final command directly. It verifies control pixels before reusing a sample.
