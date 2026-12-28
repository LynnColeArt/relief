# Choosing the next observation

Can we challenge [surface memory](surface-admission.md) without being told which observations are independent? We can predict useful interventions from measured changes. Independence itself remains unidentifiable when all available actions preserve the same bias. This non-neural bench only recommends a challenge. It has no write access to the atlas.

## Calibrated controls

Start with three noisy repeats at one pose on the 17,017-sample printed face. Repeats estimate a stable starting color and confer no trust. Use texels with channel range at most .08. The selector receives their mask, symmetric RGB probes and permissible actions. It sees no true colors, nuisance masks, condition names, acquisition IDs or independence labels.

Take eight small exposures, moving each of two light and two camera controls by ±7% of travel. Flatten each positive-minus-negative image into a row of D. Keep points with a response above .06 in any channel or control. With less than .5% support, abstain. Otherwise choose the action maximizing

    aᵀ D Dᵀ a / number of stable samples

among eight equally spaced headings per control plane. This estimates directional sensitivity using four rows regardless of image size. It can find an axis but has no preference between opposite signs. For a second move, exclude points already challenged, then subtract from each row its projection onto the first predicted response. Score the residual as before. This tests for a different pattern of change. An orthogonal response does not establish statistical independence.

A separate multiscale variant retries abstentions at ±30% before choosing one full move. The extra probes cost real observations. Comparisons fix the number of full moves, without charging for scouting or claiming an overall capture cost advantage.

### What the benchmark measures

Use a registered photographic chart with synthetic moving bands. A light-controlled shadow attenuates color by 47%. A camera-controlled reflection adds .23. A full action translates its band by up to 48 chart samples. Across 32 seeds vary their angles, widths, offsets and Gaussian noise (σ .008). Mixed combines both. Decoy offsets the reflection toward an edge. These are idealized response models with perfect registration and no loss of visibility. The camera control simulates apparent reflection motion on the chart. It does not render full 3D parallax.

A stable starting median is wrong above .10 maximum absolute channel error against the original. A challenge is a channel difference above .08 from that median. Pool counts across seeds. A pair counts the union. Uniform averages all 16 single actions. Fixed pair moves light and camera horizontally. The oracle picks the best single action after seeing all outcomes.

| Errors challenged | Uniform | Adaptive | Oracle | Fixed pair | Adaptive pair |
|---|---:|---:|---:|---:|---:|
| Shadow | 39.2% | 99.99% | 100% | 76.6% | >99.9% |
| Reflection | 39.3% | 100% | 100% | 74.8% | >99.9% |
| Mixed | 56.1% | 71.4% | 82.8% | 84.0% | >99.9% |
| Offset reflection with shadow | 53.7% | 70.2% | 82.6% | 83.8% | >99.9% |

In mixed scenes the adaptive pair also challenged **48.8% of initially correct samples**, compared with 28.0% for one adaptive move and 37.0% for the fixed pair. A displaced shadow can land on good material. Disagreement locates a question. It cannot decide which appearance to keep.

The threshold control locks the shadow until light travel reaches 20%. All 32 narrow scans abstained despite a strong full-travel response. Wider probes recovered 99.99% error exposure. Both scales abstained on all clean and permanently locked trials. A persistent mark and a persistent shadow can remain observationally equivalent. Preserve uncertainty when no intervention separates them.

[Trial counts](observation/challenge.csv) repeat the selector indices on each policy row. Indices 0–7 are light, 8–15 camera, and −1 indicates abstention. The wide policy inherits the narrow choice when available.

## Can another camera scout the light?

This separate transfer test uses all 21 available Middlebury 2006 third-size scenes at exposure 2. For each starting light, select one of two alternatives using camera 1 alone. Estimate per-channel log-median gains on camera 1 relative to light 1. Normalize corrected channels by their sum plus .03. Rank by the fraction of valid camera 1 points changing chromaticity by more than .04 in any channel. All three images must be below .98 maximum and above .08 mean intensity with valid disparity.

Only after choosing, evaluate camera 5 where camera 1's projected disparity is at least three pixels nearer, using reference disparities and the same intensity checks. No target pixels enter the ranking or calibration. This tests lighting transfer to previously hidden surfaces. It does not measure physically incorrect albedo or validate the four-control model on real cameras.

| Policy | Mean newly visible samples challenged |
|---|---:|
| Uniform or cyclic next light | 21.37% |
| Best alternate per starting light on the other 20 scenes | 24.12% |
| Camera 1 scout | 26.11% |
| Best in hindsight | 28.69% |

Weight each [scene and starting light](observation/scout.csv) equally. For the cross-scene baseline compare mean fixed minus uniform on other scenes for that starting light. If negative, use the reverse cycle (twice uniform minus fixed). The scout won 46 decisions against the other light, lost 11 and tied six. The three comparisons per scene reuse points. Midd2 fell 8.05 percentage points below uniform, while Monopoly gained 18.84. A different view can have a different mixture of materials and occluders.

## Replay

Use the [admission lab](surface-admission.md) environment, its prompt-source.png in zig-out/admission/run and the 21 scene ZIP files named in scout.csv under zig-out/physical. No sampler is needed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 bench/observation_lab.py zig-out/observation
PYTHONPATH=bench python3 -m unittest test_next_observation test_admission
```

The next test should compare intervention cost under a fixed capture budget, then check whether alternating the direction of a move can distinguish a departing shadow from an arriving one under registration error. Keep challenges separate from verification until we can make that distinction.
