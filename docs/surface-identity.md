# Surface identity in diffusion

Run 132 paired renders and the painted-versus-raised controls. The most faithful sampled markings came from full depth plus appearance, but that combination can turn marks into relief. For registered edits, explicit RGB detail transfer preserved the rock label while leaving depth untouched. See the results table and transfer study below.

## Protocol

The [fixed-seed study](fixed-diffusion.md) kept the original latent empty. Here we repeat the comparison with neutral subject-only prompts and add a separate image-to-image experiment. The four [Middlebury 2006](https://vision.middlebury.edu/stereo/data/scenes2006/) scenes, first-light view, stereo inputs, 448 × 512 framing, SD 1.5 checkpoint, depth ControlNet, sampler and seeds 1701, 6019 and 23887 carry over. No paisley, clay carving or texture instructions. Numbers are descriptive across twelve paired runs, with only four independent scenes.

Seven arms start from noise with denoise 1. Four more use VAE-encoded RGB with denoise 0.45. Compare arms within these groups. The additional source information and lower denoise limit creative freedom. All use 20 Euler steps, normal schedule, CFG 7 and control strength 1 throughout. The maps are prepared offline with the built Relief bridge. ComfyUI consumes 8-bit PNGs. The geometry prior uses two camera views and three lights. The appearance estimator uses the registered left views only.

## 1 · Geometry and detail gains

Hold the first-frame Natural light fit fixed. Separate the stereo low band B and Natural high band F with the previous 24–48 pixel cosine transition. Set white-near display scale once per scene at the 99.5th percentile of |B + F|. Test the four combinations of B gains 1 and 0.45 with F gains 1 and 0.35. This varies absolute contrast as well as the ratio. Normalizing each arm separately would erase common gain changes.

## 2 · Spectral interpretation

Encode the full 8-bit map through Relief’s native RGB palette. Independently invert with a nearest-color lookup on the 256 sampled palette entries. Compare native grayscale, direct RGB and decoded grayscale. The exact inversion check only applies to this lossless, unresized representation. JPEG, resizing and continuous-valued maps need separate tests.

## 3 · Surface identity

For three registered views under different lights, approximate log intensity per channel with log(0.015 + RGB^2.2). Subtract a σ 5 Gaussian from the channel mean of each frame. Estimate local energy V of variation across lights and S of the stationary component, each smoothed at σ 2. Weight the fine depth by V / (V + 0.22 S + 0.0004), then remove low-frequency leakage introduced by multiplication. This is a heuristic. Shadows and highlights can change, and real shape can be stable.

The appearance input restores σ 6 high frequencies of the per-channel median log image to a σ 6 smoothed first frame, followed by the inverse transform. Compare this with the blurred frame alone and the unmodified photograph, all under the same filtered depth. Also repeat the restored appearance with full depth. This channel carries color, stable shading and outlines. It is not a measured albedo map.

### Counterfactual twins

Four glyphs at four initial azimuths each have a raised Lambertian surface and a flat painted twin. Choose paint reflectance to exactly mimic first-light shading. The first RGB observations are byte-identical. Rotate the other lights by ±15° or ±120°, or leave all three identical. A second run adds independent Gaussian noise with standard deviation one 8-bit code per pixel and frame, shared across channels and twins. All images are quantized.

| Light offset | Noise | Paint amplitude retained | Raised amplitude retained | Calibrated raised height error |
|---|---:|---:|---:|---:|
| 0° | 0 | 0% | 0% | Singular |
| 15° | 0 | 0% | 6.7% | 73.2% |
| 120° | 0 | 0% | 62.6% | 2.4% |
| 15° | 1 | 13.6% | 17.4% | 3190% |
| 120° | 1 | 13.7% | 64.3% | 20.9% |

Retention is filtered RMS divided by original Natural detail RMS, averaged over trials. It measures amplitude only. At ±120° without noise, correlation to true raised detail actually fell from .481 to .409 after filtering. The separate calibrated benchmark solves the known 3 × 3 light system for scaled normals and integrates slopes with periodic centered differences. Its error is fine-band RMS relative to true raised fine-band RMS. With wide lights and noise the calibrated albedo RMS error was .0047 on both classes. Narrow lights make the solve unstable. The real photographs did not supply calibrated lighting.

### Depth checks on real photographs

Measure RMS of the control minus a σ 3 blur. In the four hand-selected marking windows, filtering reduced depth variation by 72% on wallpaper, 68% on clay deposits, 93% on the handwritten rock label and 84% on the cloth print. This is evidence of attenuation. It cannot establish which individual bumps are real.

Use held-out reference disparity only for evaluation. Smooth areas have local disparity range ≤1 pixel in an 11 × 11 neighborhood. Jumps have range ≥4. Exclude invalid neighborhoods and use the dataset's third-size disparity units. The filter reduces both kinds of variation. See geometry.csv for per-scene values and the uniform detail reduction control.

## 4 · Composition and identification

The [previous metrics](fixed-diffusion.md) measure coarse and fine edge alignment. For each of eight manually selected locations per scene, find the top 15% of source gradient magnitudes in a 29 × 29 window after σ 2.5 smoothing. A match needs an edge within six pixels, within 30° modulo contrast reversal and at least 45% of source strength. Count the location if half its samples match. These probes may saturate or match spurious texture. They do not identify objects. Cyan points in annotations.jpg show the probes. Yellow boxes show where signed σ 3 high-pass grayscale correlation measures marking fidelity. Gallery crops expand boxes to squares. Scores use the original rectangles.

### Results

| Input | Layout | Fine edges | Mark correlation | Landmark hits / 96 |
|---|---:|---:|---:|---:|
| Full depth | .484 | .334 | .187 | 85 |
| Less detail | .417 | .278 | .091 | 64 |
| Less broad | .477 | .326 | .172 | 87 |
| Both reduced | .467 | .295 | .082 | 79 |
| Direct spectral | .427 | .316 | −.059 | 79 |
| Decoded spectral | .484 | .334 | .187 | 85 |
| Filtered depth | .361 | .178 | .010 | 49 |
| Filtered + blurred start | .794 | .164 | .052 | 34 |
| Filtered + appearance | .807 | .357 | .154 | 93 |
| Filtered + original photo | .810 | .361 | .152 | 93 |
| Full depth + appearance | .863 | .503 | .325 | 95 |

Full gains gave the best mean edge scores among noise starts. Reducing fine gain cost more than reducing broad gain. Decoding reproduced all four maps and all twelve native renders pixel for pixel. Direct spectral lost to grayscale on marking correlation in 11/12 cases. Rock and cloth correlations went negative, consistent with local contrast reversals.

Restoring stable detail to the blurred start improved marking correspondence in 12/12 cases. Feeding the original photo was nearly tied. Full depth plus appearance beat filtered depth plus appearance on marking correlation in 12/12 cases. That apparent win includes embossed markings. The strongest edge scores alone would select a method that still invents relief.

For a visual object-count and occlusion check, pots.jpg rows follow the seed order. Look for two cropped upper pots, two middle pots, three lower pots including side fragments, and the upper-right rim overlapping the worn middle pot. All three separated appearance renders keep the seven main positions and that overlap. In the filtered noise start at 1701, a single upright open pot dominates and the middle layer blurs away. At 6019 the separated appearance branch invents carved leaves on the lower central pot. The original start gives discoloration there. At 23887 full depth with appearance adds diagonal decoration on the right. These are visual observations of one arrangement, not validated instance segmentation.

## Follow-up · Where did the markings go?

Round-trip the appearance initialization through the checkpoint VAE alone. Separately run the sampled output through a registered RGB detail transfer. For each RGB channel replace a fraction (1 − depth weight) of its σ 3 high-pass with the corresponding component of the prepared appearance. No masks from scoring are used. The operation leaves the depth field and sampler unchanged.

| Mark | Prepared RGB | VAE round trip | After sampling | After explicit transfer |
|---|---:|---:|---:|---:|
| Wallpaper | .986 | .377 | .217 | .950 |
| Clay deposit | .986 | .698 | .093 | .886 |
| Rock label | .993 | .795 | .137 | .968 |
| Cloth motif | .941 | .728 | .170 | .870 |
| Mean | .977 | .650 | .154 | .918 |

The first two stages use one image per scene. The last two average three seeds. Values are signed high-pass correlations, not percentages of features recovered. At 1701 the label disappears in sampling and returns with transfer. The dog’s facial outline returns only partially. Copying registered detail explicitly favors this metric and can create double edges if the output moves. A fixed depth map does not guarantee an emboss-free visual result. This is useful for aligned edits. The next test should warp or reject detail using local alignment and occlusion checks before compositing.

## Replay

Use the environment and checkpoint files from the fixed-seed study. From a built Relief checkout with four Middlebury archives in zig-out/physical, use a fresh output directory. Start ComfyUI with the absolute path to the run subdirectory as its input directory before submitting. The generation runner resumes by filename. Never mix settings in one run folder.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=zig-out/identity
python3 bench/identity_lab.py "$D/run" --data zig-out/physical
python3 bench/identity_controls.py "$D"
python3 bench/identity_lab.py "$D/run" --server http://127.0.0.1:8194
python3 bench/identity_score.py "$D" --data zig-out/physical
python3 bench/identity_transfer.py "$D" --server http://127.0.0.1:8194
PYTHONPATH=bench python3 -m unittest test_identity_lab
```

The bundle includes prepared inputs and consolidated API graphs for the eleven arms. To rescore those files, omit --data and --server from the scoring and transfer commands. The run directory also contains VAE-only outputs and twelve RGB transfers, separate from the 132 diffusion samples. Generation was submitted in batches. After runner interruptions some completed PNGs were recovered from the isolated ComfyUI output directory. Their embedded graph settings were checked against the consolidated graphs.
