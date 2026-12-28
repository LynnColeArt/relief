# Fixed-seed diffusion with Relief

## Finding

Keep Natural Image as the reference for single photographs. On these four scenes it had the strongest average coarse and fine edge alignment. Adding its high frequencies to stereo geometry improved fine edge placement in every matched monochrome comparison against geometry alone. Feeding the spectral encoding directly to this depth ControlNet generally lost spatial accuracy. No setting reliably reproduced the original surface markings.

### Mean across four photographs and three seeds

| Control | Layout | Fine edges | Texture location | Signed detail |
|---|---:|---:|---:|---:|
| Prompt only | .1792 | .1457 | .0023 | .0003 |
| Natural Image | **.5447** | **.3797** | .4795 | .0550 |
| Stereo alone | .4708 | .2261 | .1968 | .0021 |
| Split mono | .5153 | .3280 | .4429 | .0425 |
| Split spectral | .4689 | .2884 | .4428 | .0173 |
| Matched mono | .5191 | .3466 | .4020 | .0329 |
| Matched spectral | .4671 | .3276 | .3804 | .0026 |
| Scene mono | .4613 | .3627 | **.5017** | **.0765** |
| Scene spectral | .3605 | .3579 | .4665 | .0199 |

Matched mono beat stereo alone on layout in 9/12 and fine edges in 12/12 paired renders. Against split mono it won only 5/12 and 7/12, respectively. Mono beat its spectral counterpart on layout in 8/12 split, 8/12 matched and 11/12 Scene comparisons. Fine-edge wins were 9/12, 9/12 and 6/12. These are repeated observations of four scenes. Small mean differences should be treated cautiously.

### Where it works

| Source | Natural layout | Split mono | Split spectral | Matched mono | Matched spectral |
|---|---:|---:|---:|---:|---:|
| Aloe | .352 | .347 | .430 | .396 | .365 |
| Flowerpots | .526 | .562 | .434 | .599 | .486 |
| Rocks2 | .683 | .576 | .581 | .556 | .554 |
| Cloth3 | .618 | .576 | .431 | .525 | .462 |

* Aloe is a useful exception. Split spectral leads the layout scores here. Leaf directions survive, but wallpaper becomes a pronounced lattice. Background edges also contribute to the score.
* The stacked pots benefit most from matched mono. At seed 1701 the rims and overlapping silhouettes survive while worn clay turns into carved ornament.
* Rock boundaries and strata already align well with Natural. Stereo alone smooths away much of the layered structure.
* On Cloth3 the fold and diagonal background boundary are recognizable. The animal print becomes abstract ornament. The prompt incorrectly describes the print as paisley and asks for intricate details. All arms use that same prompt. This confound limits claims about recovering motif identity.

## What the node does

ReliefExperimentalFusion accepts sRGB and optional aligned grayscale white-near depth (48–1024 pixels per side, same batch and aspect). Without depth it runs Scene Ordering with vertical prior 0.65. With no support mask it weights all pixels equally. Support weights only the light fit. It represents empirical agreement here and does not estimate the calibrated shadow uncertainty studied in the previous lab.

Guided mode estimates an azimuth by robustly fitting smoothed linear luminance to normals of the scaled depth. Weak lateral fits fall back to Natural auto. The span of 32 sets relative relief units. Natural runs at radius 16 and convexity 0.65. A cosine taper in the orthonormal DCT basis takes wavelengths ≥48 pixels from geometry and ≤24 from Natural, with complementary weights between. Split uses full broad amplitude. Matched reduces broad amplitude toward Natural’s 99.5th percentile absolute range with an RMS-based floor. Both preserve the same fine component before display stretch and clipping. The node produces a white-near image and Relief spectral RGB for each field, plus geometry, support and status.

The stereo experiment uses [Middlebury 2006](https://vision.middlebury.edu/stereo/data/scenes2006/) third-size pairs (Scharstein and Pal), exposure 2, views 1 and 5 under three lights. Median StereoSGBM disparity, inpainting and median filtering supply the prior. Smoothed agreement requires all disparities valid and range below two pixels. No reference disparity enters inference. The first left image under light 1 supplies the RGB. All arms use the same 96-pixel left crop and 448 × 512 resize, so composition is evaluated relative to this framing. Scene and Natural need only the single RGB. Natural uses auto lighting, so the fusion comparison also changes lighting estimation.

## Generation and measurement

Each of 12 graphs uses a common scene prompt and negative prompt, empty latent, batch one and fixed seed (1701, 6019 or 23887). Euler, normal schedule, 20 steps, CFG 7, denoise 1. ControlNet strength 1 from 0 to 1. No source latent or reference adapter. Spectral RGB goes directly into the same SD 1.5 depth ControlNet. This tests compatibility with that model. A specially trained spectral conditioner could behave differently. The sampler receives in-memory controls. Saved PNGs quantize them.

ComfyUI b893c89, PyTorch 2.9.1+cu128, RTX 4070, deterministic mode. Replaying the saved Aloe 1701 split pair via its graph connections gave zero maximum pixel difference on both maps and both renders. Neither fusion nor sampling was cached. Cross-machine bit identity is untested.

All measurements use grayscale, excluding a 12-pixel border. Layout takes the strongest decile of gradients after Gaussian smoothing (σ 5 px), then measures the harmonic mean of bidirectional edge matches within 8 pixels and one neighboring orientation bin (eight bins modulo π). Fine edges use σ 0.9 and 2 pixels, excluding the strongest 30% of source coarse gradients. These proxies reward nearby structure including pattern repetition. They do not measure object count, semantics or metric depth. In the same fine region, texture location correlates log local RMS of high-pass residuals (σ 2 subtraction, σ 6 pooling). Signed detail correlates the residuals directly. Low signed correlation can reflect small shifts or contrast reversal as well as invented texture.

## Replay

Install the Linux x86-64 bundle by copying ComfyUI-Relief into custom_nodes, or build with Zig 0.16 using `zig build comfy -Doptimize=ReleaseFast`. Ensure SciPy is available alongside PyTorch and NumPy. Copy the three Aloe PNGs from the input folder to ComfyUI/input. Install the following weights separately, restart ComfyUI and load experimental.json. Both samplers are fixed. To compare matched outputs, move both ControlNet image inputs and the two map savers to output slots 2 and 3 (zero-based). Disconnect both optional fusion inputs for single-image use.

* [SD 1.5 checkpoint](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) in models/checkpoints, v1-5-pruned-emaonly.safetensors, SHA256 `6ce0161689b3853acaa03779ec93eafe75a02f4ced659bee03f50797806fa2fa`
* [Depth ControlNet](https://huggingface.co/comfyanonymous/ControlNet-v1-1_fp16_safetensors) in models/controlnet, control_v11f1p_sd15_depth_fp16.safetensors, SHA256 `1c4a79aa52fb63f607cb9ff479ea5aa1923b6ceb21267bd14b69bd05d7b617be`

For the complete run use a fresh directory and point ComfyUI’s --input-directory at its absolute path. Use --deterministic and CUBLAS_WORKSPACE_CONFIG=:4096:8. The runner resumes existing render filenames, so change directory for any new settings. Use the supplied inputs or regenerate from the four SCENE.zip files as in the physical fusion lab. Preparation requires that lab’s dependencies. Scoring uses OpenCV, NumPy, Pillow and DejaVu Sans.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=zig-out/diffusion
python3 bench/fixed_diffusion.py "$D/run" --data zig-out/physical
python3 bench/fixed_diffusion.py "$D/run" --server http://127.0.0.1:8194
python3 bench/diffusion_score.py "$D/run" "$D"
PYTHONPATH=bench python3 -m unittest test_fixed_diffusion
```

Next, repeat with neutral prompts and annotate a few landmarks per scene. Vary geometry and Natural gains independently, holding lighting fixed. Compare raw spectral, spectral decoded to scalar, and native scalar through identical sampling to isolate encoding loss from model response.
