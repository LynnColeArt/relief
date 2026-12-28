# Faithful depth conditioning for diffusion

Research roadmap · Baseline `e0df6dc` · Proposed experiments

**Goal.** Produce monochrome and colored depth maps that let a diffusion
workflow preserve the source scene while the artist changes its appearance.
The basket handle should still enclose the same opening, the apples should
remain distinct and the shelves should recede toward the same aisle end.
Evaluate the map and the generated images independently. Both must pass.

**First question. Can Relief put the handle in front of the grass, keep the
apples round and leave a printed weave flat?** Each requires different
evidence. A convincing normal map can coexist with a misplaced basket.
A smooth depth map can erase every strand. We need to see which decision
failed before we tune a solver.

The target is relative visible geometry from one ordinary RGB image on a
CPU. Keep automatic inference, artist assistance and experiments with known
answers separate. Preserve existing portrait behavior. Metric scale, hidden
surfaces and a universally correct interpretation of one photograph remain
outside the claim.

## What the current experiments tell us

The four review photographs are development examples. The comparison sheets
show outputs from selected workflows. They give us questions to ask of the
other workflows, with no independent depth measurements.

| Observation | First discriminating test |
|---|---|
| Library shelves, ceiling and floor share a strong vertical trend | Measure recession along each surface toward the aisle end. The ceiling and floor should recede in opposite image-row directions. |
| The basket and surrounding grass compete for detail | Move a fixed basket across three backgrounds. Then replace woven strands with their printed image. Measure background leakage and strand relief separately. |
| Corn and clouds acquire strong local relief | Separate the ordering of road, crop and distant ridge from the unresolved structure inside foliage. Change the cloud pattern while holding terrain fixed. |
| The bust has convincing features and an attached cast shadow | Move the shadow without moving the bust. Score the silhouette and signed facial detail independently. Keep this as a regression control. |

Start with the work already in the repository.

* [Scene Ordering](scene.md) keeps isolated regions at their prior. On six
  exploratory same-row pairs the combined method got three right and the
  prior one. [Guidance C5](guidance.md) reports a different nine-pair test
  where junctions alone resolved none and the upright prior got eight right.
  Replaying a supplied relation tests propagation. Reserve other pairs to
  test prediction. Zero conflicts says little without coverage.
* [Ownership](ownership.md) can merge initial regions but its tree cannot
  split a bad leaf. [The ownership experiments](ownership-experiments.md)
  already test longer connections. Check initial boundaries before adding
  another merge rule.
* [Automatic Architecture](scene.md) found a plane in seven of 284 private
  references. One family of lines gives limited information about a room.
  Determine whether a failure occurs in proposal, selection or placement.
* [Separated bands](bands.md) improved signed fine detail on head renders.
  [Periodic suppression](material.md) never activated on the 284 mixed
  references. [Chromatic correction](guidance.md) helped colored synthetic
  perturbations. None establishes that arbitrary foliage should be flat.

## How to run the program

| Stage | Depends on | Review artifact | Decision |
|---|---|---|---|
| S0 · Measurement | Current checkout | Replayable public fixtures, frozen splits and baseline report | Which errors survive a change of display scale? |
| D · Diffusion | Starts with S0 | Paired generations from known and estimated maps | Does each encoding steer the intended geometry? |
| S1 · Attribution | S0 | Controlled substitutions and failure gallery | Which missing information would change the answer? |
| S2 · Ownership and order | S1 | Cuts, supported relations and unresolved components | Can we place surfaces without relying on image row? |
| S3 · Broad shape | S1 | Room and curved-object trials with known and estimated boundaries | Which surfaces admit a useful shape model? |
| S4 · Detail | S1 | Paired material, lighting and relief trials | Which signed detail survives a change in appearance? |
| S5 · Composition | At least two useful tracks | Sequential baseline, coupled challenger and ablations | Does coupling buy anything? |
| S6 · Transfer | A surviving candidate | Locked evaluation, cost report and opt-in preview | Where is reuse justified? |

S2–S4 can proceed independently with known inputs. Advance a narrow result
to S6 on its own if the other tracks stall. At each review choose the next
experiment from the largest observed failure and leave room for a discovery
lab. Stage numbers express dependencies, not a calendar.

## S0 · Make a failure reproducible

[First basket and corridor run](s0-scenes.md) · fixtures, measurements and replay.

Extend [the scene harness](../bench/scene.py) and its [tests](../bench/test_scene.py).
Keep image loading and reporting in the bench. Exercise the same native Zig
entry points as the workflows. A small PNG/JPEG batch runner is useful here
if it removes manual steps. A new public CLI can wait for stable outputs.

1. Generate a seeded, redistributable miniature suite. Begin with two
   overlapping rounded solids against a patterned plane and a corridor
   with floor, ceiling, side walls and one occluding post. Save linear RGB,
   visible surface IDs, depth, normals, discontinuities and camera parameters.
   Generate truth from analytic intersections or an independent renderer.
   Keep truth out of the automatic input interface.
2. For each geometry vary lighting, paint, shadows and background separately.
   For each appearance change geometry as well. Include flat color, a smooth
   ramp, a painted T, true occlusion, a touching crease and a thin handle
   with a hole. Include one identical-RGB pair with incompatible truth.
   Its purpose is to expose unavoidable ambiguity.
3. Add real photographs with independently labeled patch pairs. Balance
   lower-is-nearer, same-row and higher-is-nearer cases. Include equal-depth
   controls and an explicit unknown label. Record annotator disagreement.
   Keep all views, crops and relights of one scene in the same split.
   Treat the review images and previously inspected references as development
   material. The public smoke test must run without private photographs.
4. Run flat, image-row, region prior, Scene with vertical zero and default,
   then Ownership. Run Natural for local comparisons and Architecture on
   rooms. Include Portrait and the separated workflow on their supported
   subjects. Log refusals and unchanged outputs. Compare identical input
   framing, transfer function, resolution and masks.
5. Write a manifest with revision, Zig version, image hashes, seeds, options,
   split, hardware and timing scope. Store raw float planes, per-scene rows,
   fixed-range previews and a gallery of worst regressions. Keep generated
   data outside version control. Commit generators, small expected values,
   replay instructions and the interpretation of each column.

**Scorer checks.** Inject a reversed depth map, a row ramp, a lost boundary,
a shifted ridge and a constant prediction. Verify each fails the intended
test. An all-abstaining method must have zero coverage. A known plane must
survive export and reimport without a sign change. A changed palette must
have no effect on scores.

### Score the quantities separately

| Quantity | Measurement | Guard against a misleading win |
|---|---|---|
| Placement | Median patch distance difference, far minus near. Count correct, reversed and unresolved on labeled ordered pairs. | Retain the current 7×7 patches and ±0.02 tie band for normalized distance. Report all three fractions per row stratum. Score equal pairs separately. |
| Evidence | Fraction of area and owners incident to accepted relations, connected component sizes, violated margins and fallback area | Remove the vertical prior and repeat. Graph connectivity alone cannot establish order. |
| Boundaries | Precision and recall of depth cuts within one pixel at 512 px, scaled with resolution. Measure jump sign and amplitude. | Report false cuts on paint, missed thin parts and lost holes separately. |
| Broad shape | Within-surface depth RMSE and median normal angle on valid interiors. Also report whole-scene error. | Fix the synthetic distance conversion before scoring. For arbitrary scale use one positive affine fit per scene and report it. Per-owner centering is diagnostic only. |
| Fine geometry | Signed residual RMSE after subtracting a masked Gaussian blur at σ 2 and 4 px at 512, plus ridge location, sign and amplitude | Compare with zero residual. Measure RMS spurious detail on flat targets. Exclude crossing stencils and report valid area. |
| Stability and cost | Change under relighting, resize and JPEG. Median and p95 warm CPU time, peak scratch bytes and fallback frequency at 256, 512 and 1024 | Separate decoding, solver and preview. Stable errors still count as errors. |

Follow the [detail evaluation protocol](evaluation.md). Use scene-level
paired differences and resample whole scenes for intervals. Show the worst
cases and the number of independent scenes. Treat a tiny suite as a debugging
tool. Before opening a held-out split, freeze the primary metric, minimum
useful change, permitted losses in each protected stratum and resource budget
from development measurements. Record them with the candidate revision.
If the interval spans both meaningful gain and harm, collect different scenes
or retain experimental status.

## S1 · Locate the first broken decision

[Basket ownership and corridor perspective](s1-scenes.md) · controlled substitutions and shape tests.

Run this substitution study before implementing a general optimizer. Start
from the same automatic run each time. Replace one input with known truth,
then try selected pairs of substitutions. Report both the affected stage
and the final result. These runs diagnose sensitivity, not deployable accuracy.

| Substitute | Keep estimated | If the result improves, investigate |
|---|---|---|
| Visible ownership and cuts | Placement, shape and detail | Initial region scale, missing splits, leakage across boundaries |
| Correct front/back relations | Region partition and shape | Junction reliability and graph coverage. Flag relations impossible inside a merged owner. |
| One reference distance per true surface plus known ownership | Within-surface shape | Relative offsets. Compare with known ownership alone. |
| True coarse field with detail removed | Light and fine reconstruction | Bias from the inherited shape or its scale |
| True light, then uniform reflectance under that light | Geometry estimator | Lighting sign, material response and shadow handling |

If only a pair of substitutions helps, preserve the interaction as a lab
fixture. If even the fully supported run fails, check signs, units, stencils
and model mismatch before tuning cue weights. Publish a one-page diagnosis
for the basket and corridor with a proposed next test for each.

## D · Diffusion trials from the first fixture onward

Run D alongside S0 and repeat it after each promising change. First prove
that the chosen generation workflow can follow **known** geometry in both
representations. If a perfect corridor map cannot steer the corridor, inspect
the conditioning path before changing reconstruction. Keep a small, fixed
generation panel for development and a disjoint panel for final evaluation.

### One source of geometry, two deliverables

Maintain one floating-point relative distance field with zero near and one
far, plus separate support and validity planes. Retain original aspect ratio,
orientation, crop, pixel-center transform and padding. Perform geometric
resampling on scalar distance before encoding. Use identical bounds across
paired comparisons. Log any clipping and the policy for filling unsupported
pixels. Preserve the original RGB separately for review.

* **Monochrome.** Start with white near, encoding 1 − distance. Replicate
  channels when the consumer expects RGB. Export a lossless PNG and compare
  with direct tensor input. Verify polarity, transfer, quantization and range
  at the actual conditioning input. Keep a high-precision master for replay.
* **Color.** Render the same scalar through a versioned lookup table. Start
  with [Inlet and spectral](../README.md#compare-palettes). Test direct RGB
  conditioning only with an identified consumer and documented channel
  semantics. Include its required palette if different. Inspect whether hue
  boundaries introduce false contours or tint the generated image.
* **Color through a decoder.** For scalar consumers test an explicit inverse
  lookup with a recorded palette and transfer. Measure collisions, worst
  distance error and off-palette pixels. Reject ambiguous encodings or route
  from the scalar master. Never infer distance from arbitrary RGB luminance.
  Record decoded delivery separately from direct color success. The current
  [ComfyUI spectral preview](../comfy/node.py) retains its preview status
  until a particular path passes.

Use a stepped wedge, a continuous ramp, a one-pixel wire, a hole, a flat
field and an asymmetric near corner to catch inversion, clipping, smoothing,
axis flips and resize drift. Check both file and in-memory paths, including
save/reload and the last resize. For uniform 8-bit scalar quantization with
rounding, allow half a code step plus arithmetic tolerance before resizing.
Measure color error against its actual table. Publish a compatibility table
by workflow revision, model, format, polarity, palette, adapter and tested
resolution. Leave unsupported combinations explicit.

### Paired generation protocol

1. Save a minimal ComfyUI graph per conditioning route. Pin model and
   conditioner hashes, node revisions, sampler, scheduler, steps, guidance,
   strength, control window, resolution, latent noise and prompts. Disable
   automatic depth extraction on supplied maps. Inspect the tensor delivered
   to the conditioner. For the primary trial omit RGB image conditioning
   and avoid prompts that spell out the target layout.
2. For each scene and seed compare control disabled, flat map, current
   default, candidate and known depth where available. Add a deliberately
   shifted or reversed map as a sensitivity check. Use the same initial
   latent within a comparison. Compare encodings of the same field before
   comparing different solvers. With different models report within-model
   gains separately.
3. Start development with four fixed seeds, a neutral description and a
   style change. Sweep low, middle and high control strength on a subset.
   Retain every output. Expand to unseen scenes, prompts, seeds and aspect
   ratios after freezing settings. Test image-to-image separately with
   matched denoise and a control-disabled RGB baseline.
4. Annotate source landmarks, silhouette masks, holes, object counts,
   occlusion pairs and perspective lines before generation. Blind reviewers
   to method and randomize left/right order. Compare output to source for
   normalized landmark displacement, silhouette overlap, preserved ordering,
   missing or duplicated objects and perspective drift. Count a missing
   target as a failure. Rate prompt compliance, visible artifacts and
   unintended palette transfer separately. Do not use Relief to grade itself.
5. Report per-scene win/tie/loss counts, failure rate across seeds and worst
   cases alongside the paired estimates. A plausible but rearranged still
   life fails fidelity. A perfectly traced basket with texture embossed
   into the sky fails image quality. Require a usable interval of strengths
   across seeds. Record cases where conditioning appears to be ignored.

**Interpret the controls.** If known geometry works and candidate geometry
fails, return to S1. If tensor input succeeds and PNG fails, trace conversion.
If monochrome works and direct color fails, isolate the palette and consumer.
If both ignore a moved post, the trial cannot support a claim of control.
If eliminating fine relief improves generation, keep the full reconstruction
and evaluate a separate, documented conditioning bandwidth.

## S2 · Where does one surface end and another begin?

[RGB-only arcs and room contacts](s2-scenes.md) · automatic proposals, JPEG stress and failures.

[Monochrome geometry and competing hypotheses](s2-monochrome.md) · sign ambiguity, shared light and seam refinement.

[One known orientation](orientation.md) · propagation, cycle checks and lighting reversals.

[Independent lighting evidence](illumination.md) · shadows, plane calibration, second sign checks and continuous curvature.

[Shadow ownership on real photographs and controls](receiver.md) · projection, receiver planes, lighting changes and curvature transitions.

[Multiple shadow owners](multi-shadow.md) · overlapping projections, object removals and receiver relief.

[Receiver discovery](shadow-discovery.md) · seam localization, light calibration, material classification and alternative caster sets.

[Silhouettes as structured light](curve-receiver.md) · continuous curvature, correspondence, joint illumination and held-out photographic evidence.

[Observability and fusion](observable-fusion.md) · derivative uncertainty, protected detail, silhouette hypotheses and physical stereo controls.
[Fixed-seed ComfyUI evaluation](fixed-diffusion.md) · integrated geometry, Natural detail and paired monochrome and spectral diffusion controls.
[Surface identity](surface-identity.md) · gain sweep, spectral decoding, paint versus shape and landmark checks.
[Appearance transport](appearance-transport.md) · visibility, cached observations and sampler protection on moving geometry.
[Persistent surface memory](persistent-memory.md) · recursive generation, subpixel tracking and repeated occlusion.
[Surface intent](surface-intent.md) · bounded atlas, edit provenance and 50 successive generations.
[New surface identity](surface-admission.md) · proposal, authorship, independent observations and a held-out check.

1. On the S0 fixtures measure how often a single initial leaf spans a true
   cut. Sweep the existing merge scale. Compare a finer partition, a local
   split only at disputed boundaries and the current tree. Track fragmentation
   on printed surfaces as well as lost contact edges between similar apples.
2. Distinguish continuity, a crease, an occluding boundary and an unknown
   boundary. A crease permits a slope change while maintaining contact.
   An occlusion blocks smoothing and may support an order. A color edge
   alone earns neither a jump nor an ordering vote.
3. Compare T junctions, enclosure, their combination and the vertical prior
   on identical partitions. Deduplicate votes from the same contour. Test
   painted junctions, interrupted contours, repeated rails and cycles.
   Record relations before solving and residuals afterward.
4. For disconnected areas compare neutral placement, the labeled upright
   prior and a single artist relation. Score transfer on untouched pairs.
   Preserve the source of each decision in the diagnostic view.

**Advance** when more difficult pairs are resolved at a bounded reversal
rate without losing thin structures. If cuts improve but order stays unknown,
export the cuts for S3 and S4 and leave placement open.

## S3 · Recover broad shape on each visible surface

**Rooms.** Begin with known plane masks. Extend the [facade experiment](scene.md)
to compare one dominant family with multiple vanishing directions and
piecewise affine inverse depth under a pinhole camera. Use independent
wall, floor and ceiling supports. Fit shared depth along verified contact
lines. Leave the post discontinuous. Check positive depth throughout each
plane and reject unstable intersections. Compare known camera, estimated
camera and no perspective cue. Then remove the masks. Include off-center
views, camera roll, parallel lines, paintings of corridors and curved vaults.
Measure slopes on held-out lines and recession on both sides of the horizon.

**Objects.** On solids, compare constant, planar and quadratic
[owner fits](ownership.md) with silhouette-based volume and shading
refinement. Test bowls beside domes, partial occlusions, handles and touching
objects. Vary light direction while keeping the object fixed. A convex
default that fills every cavity fails. Keep alternate signs or abstain
where shading cannot decide.

**Outdoors.** Test a ground plane only where supported. Compare a road with
an uphill road and a scene with no visible ground. Score broad layers before
individual leaves. Require the distant ridge to survive cloud and foreground
changes. Record sky handling as an explicit assumption.

Advance each family separately. When geometry works only with supplied masks,
retain a guided option and return the automatic failure to S2.

## S4 · Which image structure belongs in the depth map?

Cross flat and corrugated surfaces with uniform paint, printed stripes,
irregular color and neutral cast shadows. Include woven geometry, a printed
copy and sparse real blades over a flat background. Hold out orientations,
frequencies and materials together. A painted copy can match a real weave
exactly in one exposure. In that case test whether the system signals
ambiguity and what an additional cue would resolve.

Compare [Natural](natural.md), zero detail, [separated refinement](bands.md),
existing material corrections and a plain blur at matched detail energy.
Then test one cue at a time.

* Inspect gradient direction and signed response across scales within each
  owner. Compare structure-tensor coherence against a simple contrast gate.
  Printed lines can be coherent and real foliage can be irregular.
* Vary chromaticity at fixed geometry and move neutral shadows separately.
  Test [photometric observability](guidance.md) with both lighting signs.
  A rejected lighting fit contributes no positive evidence.
* Estimate a bounded detail correction only on supported stencils. Compare
  full detail, attenuated detail and no correction. Measure changes to
  object means and cross-boundary leakage, especially around the handle.

Keep a cue only if it reduces false relief while retaining measured signed
geometry better than the simple controls. Run D at several detail strengths.
Record the finest scale that improves generation at each output resolution.

## S5 · Earn the complexity of a joint solve

Start with the simplest composition. Place owners, fit broad shape and add
a bounded, zero-mean residual within each supported owner. Keep a bypass for
each stage. Compare this with the best individual method and a fixed blend.
Do not combine a display-stretched Natural preview with a scene distance map.

If the sequential method loses information, test a fixed-support objective
in normalized distance d. Let D take oriented differences on uncut edges,
g be signed differences converted to the same units, p a coarse prior,
and m_i(d) the mean over a fixed visible patch i. For a front patch i and
rear patch j, require the latter to be farther by at least δ.

```
E(d) = Σ_e w_e ((D d)_e − g_e)²
     + Σ_x a_x (d_x − p_x)²
     + Σ_ij b_ij max(0, δ_ij + m_i(d) − m_j(d))²
     + λ ‖H d‖²,                         0 ≤ d ≤ 1
```

Use second differences H only inside smooth surfaces. Exclude creases from
curvature stencils. Normalize term weights for sampling density. Fit any
local relief gain on development data and freeze it. Do not treat directional
support as a calibrated probability or count the same prior twice.

With fixed masks, operators and nonnegative weights this is convex.
Uniqueness needs separate checks. Differences leave additive offsets free
and inequalities need not fix them. Mark unanchored components and choose
an explicit display convention. Changing ownership, camera or lighting
belongs in separate hypothesis trials. Verify tiny cases against a dense
reference, then measure sparse iterations, objective decrease, peak memory
and margin violations. Drop coupling if it cannot beat the sequential result
on both its targeted failure and the downstream panel.

## Discovery labs

**Reserve one of every four experiment slots for open exploration.** This
is a starting allocation, adjustable at each review. Leave the slot unnamed
until results arrive. A repeatable surprise that invalidates an assumption
can interrupt a stage immediately. Keep the last reproducible baseline
available while investigating.

A lab starts with one observation, one competing explanation and the
smallest experiment that distinguishes them. Budget one short cycle before
expanding. No production interface is required. A negative result, a new
fixture or a better diagnostic can close a lab successfully.

| Possible trigger | First experiment | How it could change the plan |
|---|---|---|
| A slightly softened depth edge preserves a thin handle better | Sweep edge width with fixed geometry and latent noise | Move antialiasing work to export and preserve sharp internal cuts |
| Colored depth preserves layout but changes the scene's colors | Swap palettes at fixed distance, compare decoded and native paths | Separate channel semantics from geometry work |
| Two incorrect local signs yield a convincing global render | Relight known shapes and inspect signed residuals | Keep competing light hypotheses longer |
| One relation fixes many remote objects | Withhold nearby pairs and compare one random relation | Open a guided placement track |
| Open slot | Choose from an unexplained success or failure at review | Amend, reorder or retire a stage |

For each lab, add a short entry under the existing research documentation.

```
Observation and smallest replay
Question and rival explanation
Inputs, revision, seed, time budget and stopping rule
Prediction made before the run
Result, counterexample and saved evidence
Decision: promote / repeat with fresh data / park / retire
Roadmap change and next unanswered question
```

Promote a finding after replay on a second scene family or narrow its scope
explicitly. Convert the smallest failure into a regression fixture. Move any
inspected holdout into development before tuning against it. Preserve the
old result and rationale when a new finding changes direction.

## S6 · Release by demonstrated use

A release report must answer the following for **each** supported monochrome
and color route. A passing portrait route cannot qualify a room or landscape.

- Does the raw map retain source framing, relative placement, silhouettes,
  cavities and useful surface shape on unseen scenes?
- Does the exact delivered representation survive the workflow, including
  polarity, range, color handling, resize and save/reload?
- Does it steer generation better than disabled control and the current
  baseline across the frozen panel, with acceptable prompt fidelity,
  artifact rate and worst-scene behavior?
- Do existing portraits, native tests and ComfyUI workflows still pass?
  Can users identify weak evidence and recover through a mask, relation
  or existing workflow? Are runtime and memory within the recorded budget?

Ship an opt-in graph, example input, paired maps, generation settings,
failure gallery and compatibility table for every passing route. Keep
unsupported combinations labeled experimental. The overall goal stays open
until both representations have a reproducible generation workflow. State
whether color was consumed directly or decoded. Change defaults only after
a separate regression review.

## First review packet

1. A corridor with a movable post and a basket proxy with two rounded objects,
   a thin loop and replaceable printed background. Include truth and replay.
2. Raw baseline maps, prior-disabled comparisons, boundary diagnostics and
   the first S1 substitutions. Show the most instructive failure at full size.
3. A monochrome and color round-trip sheet plus paired generations from
   known depth, current depth and disabled control. Include the moved-post
   check and record any missing consumer support.
4. One decision about the next track and one **unassigned lab slot**. If
   the generation controls fail, repair the experiment before interpreting
   any solver ranking.
