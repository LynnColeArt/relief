# Surface memory and intentional change

**Repeated appearance is evidence of a change. Only an editor action establishes intent in this experiment.** At frame 21 the repeated, unrecorded diamond satisfied our change detector over 84.6% of its material points. Automatically accepting such changes would preserve a deliberate test artifact. Keeping a separate trusted layer let the same mark disappear while recorded paint survived.

## Protocol

One 50-frame recursive chain, using the [previous scene](persistent-memory.md) and changing the seed to 1701 + 7919 × frame. The atlas starts from one RGB view. Each step projects its current material state into a new pose, supplies RGB, depth and a noise mask to an external sampler and reads the generated observation back in material coordinates. No clean future RGB or post-sampling repair. Relief uses analytic geometry, visibility tests, filters, fixed arrays and update rules. Only the downstream ComfyUI benchmark uses neural models. It retains the [transport study](appearance-transport.md) SD 1.5 depth ControlNet settings, Euler, 20 steps, CFG 7, 448 × 512 and denoise .45.

The benchmark is a controlled sequence with photographic textures, supplied material coordinates and synthetic light. We explicitly injected the false marking. The experiment does not estimate how often spontaneous drift occurs or recover an artist's intentions from pixels.

## 1 · Fixed-size atlas

Two material charts share a 337 × 560 array. Preserve original RGB for restoration, trusted RGB for the current design and dynamic RGB for the latest visible samples. Store known, edited and seen bits in byte arrays. The appearance state uses 7,360,080 bytes. Ownership, two residual estimates and two saturating counters add 3,585,680. Total persistent array payload is 10,945,760 bytes (10.44 MiB), independent of sequence length at this resolution. This excludes Python overhead, transient raster buffers, the external generator and diagnostic files.

An observed point can update broad context through 35% of its smoothed difference from trusted color. Only a scoped edit changes trusted color. Missing material falls back to prior dynamic samples, then the surface mean. Protect high contrast inside reliable surfaces using the existing sampler mask. At grazing angles compressed samples can be missed. Previously unseen areas have no reliable reference to restore.

## 2 · Intent, drift and competing explanations

The editor supplies an owner, expected revision, material mask and paint color, or an explicit restore. Reject stale revisions, invalid colors and cross-owner masks. A restore returns to the initial material in that region. This is a scoped restoration, not a general undo stack. The harness simulates the editor commands. There is no production UI or automatic acceptance of a prompt edit.

| Frame | Recorded action |
|---|---|
| 8 | Paint a red diamond on cloth |
| 18 | Underline the stone's number |
| 32 | Restore the original cloth under the diamond |
| 40 | Paint the cloth diamond again |

A second, unrecorded diamond was inserted directly into sampler inputs on frames 9–11, 19–21, 29–31 and 40. It also received mask protection on those frames to make it look convincing. This is a stress test of retention. The controller has no instruction to erase the false diamond. It never grants generated samples permission to replace the design.

| Region | Mean red coverage while present | Mean while absent |
|---|---:|---:|
| Cloth paint | 94.8% over 19 views | 0% over 4 views |
| Stone underline | 99.1% over 33 views | 0% over 17 views |
| Injected copy | 94.3% over 10 views | 0% over 9 views |

For views with more than 100 projected pixels in a mark, coverage measures the fraction whose red channel exceeds both others by .25 on a unit scale. Average views equally. This tests the expected footprints. It does not rule out unrelated artifacts elsewhere. Faint surface changes remain in the generated images.

### Evidence without edit records

The detector tracks normalized chromaticity and log intensity differences per visible material point. Subtract the median log gain separately for each surface. Require three agreeing observations before proposing review. Occlusion pauses the counters. Visible agreement with the trusted material resets them. Chromaticity magnitude and consistency thresholds are .20 and .13, and log intensity thresholds are .30 and .15. The diagnostic was replayed from the saved observations. It never controls the sampler. Color alone flagged 80.8% of the false diamond at peak. Including tone raised that to 84.6%. Outside all three mark masks, the peak flagged fraction of originally known material was .18%.

Separate controls used 50 randomized patches per condition over eight exposures with noise and intermittent occlusion. A trial counts as flagged when more than 40% of the patch qualifies at once.

| Intervention | Color alone | Color + tone |
|---|---:|---:|
| Persistent color | 50/50 | 50/50 |
| Three-frame color burst | 50/50 | 50/50 |
| Single-frame color | 0/50 | 0/50 |
| Global exposure only | 0/50 | 0/50 |
| Persistent local darkening | 0/50 | 50/50 |

The same exact histories were assigned alternative explanations in twins.csv. Those rows are counterfactual labels, not independent trials. Darker pigment and a stationary local shadow can have identical observations, as can a recorded stroke and a recurring artifact. An unrecorded intentional change therefore stays pending too. The detector is a proposal mechanism. It cannot resolve those twins.

## 3 · Deformable geometry

Integrate unit-length tangents independently along cloth rows. Tangent direction varies with horizontal coordinate, vertical position and time, inducing wrinkles, twisting and overhangs. The orthographic rasterizer chooses the nearest depth at each projected column, then overlays a separately translating and rotating stone. There were overlapping cloth projections in 25 frames, reaching 18,821 multiply covered pixels before the stone overlay. The face was completely hidden at frame 15. This is a kinematic model with row-wise length preservation, no cloth dynamics, no independently textured back side and no inferred deformation field.

## 4 · Long-horizon fidelity

Signed correlations of grayscale detail after σ 3 Gaussian subtraction against the projected trusted reference. Face and number are scored inside material-coordinate windows with at least 501 visible pixels. Frame 18 onward the underline can enter the edge of the number window. The clean reference retains its original visible lighting, so these are appearance comparisons rather than absolute albedo measurements.

| Frame | Printed face | Handwritten number region |
|---|---:|---:|
| 10 | .863 | .905 |
| 20 | .868 | .936 |
| 30 | .876 | .935 |
| 40 | .868 | .922 |
| 50 | .838 | .912 |

The face averaged .810 over 37 eligible frames and fell as low as .590. The label averaged .911 over 50. Single-sequence checkpoints do not establish a general drift rate. Uncertain contours, new surfaces and changes outside recorded scopes remain open problems. Next test a real editor's brush and erase events, ambiguous prompt-only changes and repeated observations under controlled relighting.

## Replay

Use the Relief checkout, its bench dependencies and the same downstream models as the transport lab. Start an isolated server with the absolute run folder as input. Use a fresh directory for new settings. Existing frames resume after checking their input PNGs. The bundle includes the initial image, all 50 generated frames, all API graphs and controls, measurements and scripts. Omit --source and --server for a local replay check with the saved run folder.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=zig-out/intent
python3 bench/intent_chain.py "$D/run" --source zig-out/persistence/run/initial.png --server http://127.0.0.1:8194
python3 bench/intent_controls.py "$D"
python3 bench/intent_score.py "$D"
python3 bench/intent_chain.py "$D/run"
PYTHONPATH=bench python3 -m unittest test_intent
```

The evidence and revision checks were integrated into the replay path after the sampling run. The original run used the same atlas writes directly. All 150 RGB, depth and mask inputs were reproduced byte for byte at the pixel level. The scorer also checked the embedded settings of all 50 generated outputs.
