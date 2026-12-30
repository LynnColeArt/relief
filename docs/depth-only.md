# G34–G37 · Placing a skyline with depth alone

On the [G33 field](skyline.md), changing the **values** of the depth map let the generator follow an existing contour. There was no need to move the contour, add a mask or initialize from the photograph. A second experiment moved the depth step up 48 pixels. The generated ridge moved about 47 pixels with the new curve and essentially stayed put with the previous encoding.

These are development results on one landscape and one external generator. Relief remains non-neural. The curve is experimental and leaves production exports alone.

## G34 · Does the generator use the ridge?

Start with the saved 512 × 384 white-near shaded monochrome guide. [Trace](../bench/depth_sky.py) a connected path through its smoothed vertical gradient. The path is within about 3 px on average of the eleven original reference marks. Subtract a softened 0.24 step at that path and add it back 48 rows higher. This leaves the field edge in place. The separate removal control also changes the level of everything below the ridge.

Keep noise, prompt and sampler paired across conditions. On the five original seeds the visible ridge was about 98 px too high, and stayed there even when we removed the step. The original map gave little more edge support at the desired position than the prompt alone (13% versus 11%). The problem survived an accurate input contour.

## G35 · Change only the range

Interpolate linearly between these knots before byte quantization. The mapping is strictly increasing in floating point. Rounding can merge neighboring levels. The main comparison needs no ridge detector at inference.

| Input | 0 | .22 | .46 | .60 | .82 | 1 |
|---|---:|---:|---:|---:|---:|---:|
| Output | 0 | .015 | .10 | .32 | .95 | 1 |

| Control | Seeds | Target error, px | Edge support at target |
|---|---:|---:|---:|
| G33 | 5 | 97.7 | 13% |
| Step removed | 5 | 98.2 | 17% |
| G33 raised | 5 | 49.8 | 11% |
| Remapped | 5 | 4.6 | 89% |
| Remapped raised | 5 | 4.1 | 97% |
| Subtract .16 and clip | 5 | 55.5 | 63% |
| Compress far range only | 5 | 4.3 | 93% |
| Remapped spectral | 5 | 4.6 | 97% |
| G33 additional seeds | 3 | 98.4 | 6% |
| Remapped additional seeds | 3 | 4.0 | 100% |

Raised rows use the raised target. To estimate motion, subtract the paired generated y coordinates directly. A stationary ridge already too high will look closer to the raised target. After subtracting each image's average vertical bias, the five-point shape error also fell from about 18 to 4 px with remapping.

## G36 · Can text place the ridge?

[Assign three phrases](../bench/depth_regions.py) to sky, mountains and land with soft depth-derived masks. Combining the same phrases globally gave 34% support. Regional conditioning reached 88% and followed the shifted boundary at 96%. Trees sometimes occupied the mountain band. This extra machinery had no clear advantage over the simple curve for this scene.

## G37 · Which values matter?

[Keep the near end unchanged](../bench/depth_range.py) from .60 upward while compressing distant tones through the first three knots. That alone recovered placement. A constant offset was unreliable. This implicates the encoding of distant surfaces in this ControlNet's response. The test cannot distinguish absolute tone from local contrast or explain the model's training.

Freeze the full curve for three extra seeds. Also test three seeds each under simulated dimming, side gradient and gamma changes to the upstream image. Their respective errors were about 3.8, 3.7 and 3.8 px. [Encode color](../bench/depth_palette.py) with the native spectral ramp and the earlier luma constraint. Its placement matched monochrome within measurement uncertainty.

I saw no clear buildings across the eight remapped daylight, nine simulated lighting and five remapped spectral outputs. Tree lines, mountain texture, road and crop identity still varied. A good boundary score alone cannot establish fidelity. Next freeze both curves across independent landscapes, score peaks and valleys blindly, and check whether quantization erases distant detail. Include scenes without mountains before choosing any default.

## Measurement and reproduction

[Visual estimates](depth-only/marks.csv) are unblinded readings from comparisons at five columns, uncertain by several pixels, especially with trees. Compare against linearly interpolated G29 marks. [Scores](depth-only/response.csv) include mean absolute error, signed bias (positive downward) and mean absolute residual after centering. Blank cells mean unmarked. Edge support is the fraction of columns where smoothed generated luminance drops by more than .10 from five pixels above to five below the depth trace. Clouds and trees can trigger it. Both original and raised traces are scored independently.

The 26 ComfyUI jobs produced 75 images. Use SD 1.5, depth ControlNet v1.1 at strength 1, Euler normal, 20 steps, CFG 7. Start from empty latents at full denoise. The shared field prompt names the cornfield, road, mountains, clouds and sky. Only G36 changes its wording. Original seeds were 1701, 6019, 23887, 40111 and 59833. Additional seeds were 77023, 82109 and 93001.

Use the [G33 environment](skyline.md) and its four saved field gray PNGs. Point a separate ComfyUI input directory at RUN. Omit the server arguments to prepare maps offline. The last command reads execution records, checks image names and sampler inputs, and scores outputs. Re-mark any regenerated images that differ.

```sh
PREV=zig-out/g30/run
RUN=zig-out/g34/run
SERVER=http://127.0.0.1:8194
python bench/depth_sky.py "$PREV" "$RUN" --server "$SERVER"
python bench/depth_regions.py "$RUN" --server "$SERVER"
python bench/depth_range.py "$PREV" "$RUN" --server "$SERVER"
python bench/depth_palette.py "$RUN" --server "$SERVER"
python bench/depth_response.py "$RUN" docs/depth-only/marks.csv
```
