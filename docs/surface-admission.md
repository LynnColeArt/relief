# When a new surface earns trust

A surface can acquire a **working appearance** on its first reveal. It can acquire an **authored identity** when an editor explicitly adopts a design. To claim that it matches a physical surface, we need observations that could disprove the current appearance. Keeping those three decisions separate let us fill a hole without making an unsupported claim about the material.

The four experiments below use the [surface atlas](surface-intent.md) and [transport protocol](appearance-transport.md). Relief's inference and history are non-neural. ComfyUI is an external test consumer. We ran 33 SD 1.5 depth ControlNet samples at 448 × 512, 20 Euler steps, CFG 7 and seeds 1701, 6019 and 23887. Fifteen prompt tests use denoise .67. Three first reveals use .68. Fifteen return samples use .45. The Python prototypes do not change production solver defaults.

## First reveal and admission

The starting image is the previous experiment's generated frame 15. The printed face is fully occluded. Only that covered frame, supplied projection and depth, and a generic panel-and-stone prompt enter first-reveal generation. We do not give it the original design. We store the first generated proposal by material coordinate and replay it 50 times to test duplicate handling. Repetition adds zero observation votes. These replays are calls to the atlas, not additional generations.

Each point starts unknown. A generated proposal can supply temporary RGB. One registered capture yields an observation, two agreeing ones give support and three give provisional consensus. We reject duplicate acquisition roots and lighting IDs. A channel range above .08 on normalized RGB makes the point disputed. The three-sample median needs a separate check within .08 per channel under a changed setup to become verified. A missing check leaves consensus provisional. A failed check disputes the point. These thresholds and the three-slot window are experimental. Acquisition IDs, registration and setup changes must come from the caller. Different IDs cannot establish physical independence.

For controlled evaluation we render three light fields and a fourth check from the known initial photographic texture, adding independent Gaussian noise (σ .008) and compensating the supplied light field. Pose numbers 10, 20, 30, 40 and 50 are projection templates, not a chronological series of independent camera exposures. The 17,017 material samples in the face window were absent in the covered input. A wrong admission has maximum absolute color-channel error above .10. The same simulated evidence is used for each sampler seed. [Consensus counts](admission/simulated.csv) and [confirmation counts](admission/checks.csv) record the ablations.

| Condition | Points meeting rule | Wrong among them |
|---|---:|---:|
| Clean three-view consensus | 17,012 | 0 |
| Moving shadow, three-view consensus | 9,489 | 0 |
| One glare-contaminated observation | 12,253 | 0 |
| Same shadow across three views | 16,775 | 4,260 |
| Fourth light, shadow still present | 16,774 | 4,260 |
| Fourth light, shadow removed | 12,288 | 2 |
| Clean observations and clean check | 17,011 | 0 |

Merely changing lighting metadata did not remove the bias. With the shadow removed, the check retained 72.2% of the region. The archive's identity.npz contains a verification mask, states and only verified BGR values. Unverified entries are zeroed. Setup-specific flags are returned as a snapshot, not permanent proof. There is no automatic late-evidence invalidation or replacement of a full three-capture window yet.

### What the generator saw

We compared five ways to present the surface at the return pose. The temporary branch uses the fourth view for disputed pixels in the render input only. It leaves the verified snapshot untouched. The [scores](admission/reveal.csv) average signed grayscale high-pass correlation (σ 3) against the actual design in the newly visible face region. MAE measures mean absolute BGR error on a unit scale.

| Input | Correlation after sampling | MAE |
|---|---:|---:|
| Reuse the generated guess | .008 | .201 |
| Accept the shared shadow | .552 | .065 |
| Hold the discrepancy and fall back to the guess | .497 | .073 |
| Temporarily display the fresh observation | .858 | .025 |
| Clean three-view consensus | .840 | .027 |

The small difference between the final two rows is not evidence of superiority. The fourth image carries actual texture. This shows the value of temporary display separate from durable trust. The sampler did not reconstruct the hidden print from imagination. The clean and biased consensus rows are deliberate rendering ablations, not verified writes.

## Independent illumination on photographs

Use the original Middlebury 2006 third-size Aloe, Flowerpots, Rocks2 and Cloth3 pairs. Select view 5 points hidden from view 1 using reference disparity. Both disparities must be valid and the source projection at least three pixels nearer. Rotate the three illumination settings through the held-out role. Check two-light agreement on chromaticity at exposure 2, excluding very dark or saturated samples. Compare their mean to the third light at a maximum-channel tolerance of .04. In the second run, estimate per-light channel gains using only shared surfaces, including a calibration sample of the held light. No newly exposed points participate in calibration.

| Comparison | Accepted by pair | Exceed tolerance on held light |
|---|---:|---:|
| Raw chromaticity | 17,476 | 12,734 (72.9%) |
| After shared-surface calibration | 38,371 | 5,464 (14.2%) |

Each row draws from 49,827 eligible point-light comparisons. These include repeat pixels and differ in accepted membership. Even after calibration, 1,726 of 11,456 disputed comparisons exceeded tolerance (15.1%). The pair gate alone poorly separates future errors. Treat this as an illumination consistency test. Three photographs cannot test the fourth-view verification rule or provide true albedo. [Per-scene measurements](admission/photos.csv)

## Prompt-directed edits

Hold initialization, seed and geometry fixed for neutral, red fabric and red stone instructions. Add an explicit stone-only noise mask, then a simple red initialization derived from the source stone luminance. Target and color are scripted constraints, with no language parser in Relief. Red means R exceeds both remaining channels by more than .20. Score all target points and measure mean absolute cloth RGB change from the input. [Measurements](admission/prompt.csv)

| Instruction | Red stone coverage | Mean cloth change |
|---|---:|---:|
| Neutral | 0% | .137 |
| Red fabric | 0% | .137 |
| Red stone | 0% | .132 |
| Red stone + scope | 0% | .016 |
| Red stone + scope and red initialization | 97.3% | .016 |

The mask localizes editing. The color prior supplies the missing appearance. Treat prompt results as candidates until the operator approves a scoped change.

## Reversible history

The [branch replay](admission/history.csv) starts with an unknown cloth region, simulates adopting the first generated design, adds a disjoint 531-point underline on the stone, then locally undoes the cloth adoption. All 531 underline samples survive. Switching back restores exact RGB and authorship. A sibling branch uses reference material instead. Tests reject stale heads, cross-owner writes, undo across overlapping changes and undo of an unrelated branch. Authorship grants design authority only. A branch cannot contribute a physical capture. The patch journal grows with edits. The evidence window has fixed capacity.

## Replay and review

Use the previous bench environment and ComfyUI setup. The bundle includes all prepared inputs and sampler graphs. For offline replay use the extracted folder as D and omit --source and --server. For new generations start with an empty D/run and configure ComfyUI to read that directory. API jobs resume by filename. The photo control also needs the four third-size archives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=zig-out/admission
S=http://127.0.0.1:8194
python3 bench/admission_sampler.py "$D/run" --source zig-out/intent/run --server "$S"
python3 bench/admission_reveal.py "$D" --server "$S"
python3 bench/admission_photos.py zig-out/physical "$D"
python3 bench/admission_report.py "$D"
PYTHONPATH=bench python3 -m unittest test_admission
```

Priority review questions are how to validate acquisition independence, how to replace a disputed candidate without losing its provenance, and how to adapt the tolerance to local registration uncertainty. Stable shared bias remains the critical failure case.

See [Choosing the next observation](next-observation.md) for measured challenges without independence labels.
