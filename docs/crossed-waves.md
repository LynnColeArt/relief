# Recoverability atlas II · Crossed waves

What happens to a weak diagonal ripple when we add a much taller corrugation?
This [Zig experiment](../bench/reconstruction/crossed.zig) tests 143 placements
of that ripple in the 2D frequency plane. Each trial is paired with the
ripple alone. The estimator sees only one exposure at a time.

```sh
zig build crossed -Doptimize=ReleaseFast -- --seed 41
```

Open the printed HTML path. The default view shows [joint nonlinear
refinement](joint-refinement.md) at 40× and 90°. Select 45° to compare
with the earlier cancellation results. To reproduce the earlier trial below, set
the height ratio to 20×, select B = (−3, 6), set the estimator to **Search for two peaks**,
then select **Show first B loss in search**.

![The search replaces diagonal detail with a false harmonic on trial 11](crossed.png)

## What changes when a second wave enters the image?

At 45° light azimuth, the table counts cells passing the joint recovery
rule out of 143 tested vectors. The fixed wave A has period 8 px. Its
peak height varies while the second wave B stays at 0.01 px.

| Height ratio A/B | Both vectors supplied | Both vectors searched |
|---:|---:|---:|
| 1 | 113 | 113 |
| 20 | 112 | 97 |
| 40 | 105 | 0 |

For B = (−3, 6) at 20×, the ridge families cross at 63.4° and B has
period 4.77 px. Search recovered B alone 100 times out of 100. With A
present, search recovered both 79 times (pointwise Wilson 95% interval
70–86%). On the other 21 trials the two strongest bins were A and 2A.
Supplying the true vectors gave 100 joint hits. The two-peak heuristic
lost a signal that was still measurable.

The map also contains a special case at B = (8, 0). The true wave and the
second harmonic occupy the same bin. Giving the inverse the right vector
cannot by itself separate the two contributions. The false harmonic map
excludes this cell.

## Nonlinear harmonic cancellation

![Side-by-side search and cancellation results at 40×](cancellation.png)

The [cancellation estimator](../bench/reconstruction/cancellation.zig) gets
the measured spectrum and calibrated light. It does not receive the strong
wave's identity, its height, the phase of either wave or the solo exposure.
For a solo tile it uses the original single-peak search.

At **40×**, the following counts use the same 143 cells and 100 paired
trials per cell at each azimuth. The first three columns after azimuth
count cells with at least 90 joint hits. The last two count individual
trials, each out of 14,300.

| Azimuth | Peak search | Cancellation | Known vectors | Joint hits after cancellation | Misses converted to hits |
|---:|---:|---:|---:|---:|---:|
| 0° | 0 | 116 | 115 | 12,862 | 12,836 |
| 30° | 0 | 105 | 104 | 11,918 | 11,860 |
| 45° | 0 | 104 | 105 | 11,411 | 11,304 |
| 75° | 0 | 110 | 116 | 11,896 | 11,698 |
| 85° | 0 | 116 | 122 | 12,071 | 11,860 |
| 90° | 0 | 0 | 0 | 0 | 0 |

At 45°, joint recovery rose from 107 to 11,411 trials. No previous joint
hit was lost. The two-peak search selected the spurious 2A component
14,093 times in the 14,200 trials where 2A was absent from the geometry.
Cancellation selected it zero times. For B = (−3, 6), hits
rose from 0 to 99 out of 100.

Cancellation and the known-vector estimate passed 103 cells in common.
The known-vector estimate alone passed (−8, 3) and (−7, 3), where
cancellation scored 47 and 80 hits. Cancellation alone passed (8, 0),
where B coincides with 2A. Subtracting the predicted shading at that bin
gave 97 hits against zero with the linear known-vector estimate.
Supplying frequencies does not correct biased coefficients.

At 45° and equal heights, all three methods passed 113 cells. At 20×,
cancellation passed 113 compared with 97 for search and 112 for known
vectors. The sweep reuses seed 41. It characterizes these cells and does
not provide a held-out estimate on other surface families.

### Algorithm

1. Choose the strongest measured bin k. Estimate its complex height z
   using the calibrated linear inverse defined below.
2. Render that wave with full normal normalization and the sensor filter.
   Let R be the original measured spectrum minus this prediction. Apply
   the linear inverse to R at k and add the complex correction to z.
   Recompute R from the original input after each update. Stop at correction
   magnitude below 1e−10 or after eight renders. Use the original two-peak
   estimate if the dominant response is null or peak slope reaches one.
3. Choose the strongest remaining bin distinct from k and its conjugate.
   Estimate its signed height from R. Retain the fitted z for the first wave.

A single periodic wave has only 32 possible phase offsets on the tile.
A 32-point FFT of its nonlinear radiance gives the harmonics. Scatter
harmonic j to bin j times the selected vector modulo 32, multiplying by
the blur response and the extra FFT normalization factor 32. Accumulate
aliases, including harmonics folding onto the fundamental. A unit test
compares this subtraction against a spatially filtered 2D render.

Only the dominant wave's own shading is subtracted. Interactions between
waves remain. A wrong first peak can still derail the fit. At 90° A has
no linear response and the three earlier estimators fail the signed joint criterion.

The schema 3 CSV repeats the paired diagnostics on each estimator row.
Count them once per condition. The joint_rescued and joint_regressed
columns compare cancellation with search. The lost_b and gained_b columns
compare each estimator with its own solo control. The raw cancelled record
contains the two selected vectors, fitted coefficients and an applied flag
indicating whether the estimator used cancellation or fell back to search.

## Why the diagonal band and the false peak appear

For image coordinates $r=(x,y)$ with y increasing downwards, define

$$
z(r)=a\cos(k_A\cdot r+\phi_A)+b\cos(k_B\cdot r+\phi_B),
\qquad k_j=2\pi m_j/32.
$$

The integers are $m_A=(4,0)$ and $m_B=(u,v)$ with $-8\le u\le8$,
$0\le v\le8$. On the horizontal axis keep only positive u to avoid
conjugates. Omit the coincident vector. Each cell is a different surface
family. The grid samples some radii more densely than others, so pass
counts describe this grid alone.

With $g=\nabla z$, $L=(l_x,l_y)$ and $c=-l_z>0$, the exact diffuse renderer
uses $I=\rho\max(0,c+L\cdot g)/\sqrt{1+|g|^2}$. Away from clipping,

$$
I/\rho=c+L\cdot g-\tfrac12 c|g|^2+O(|g|^3).
$$

The linear signal for mode j is proportional to $L\cdot k_j$. At azimuth
45° it vanishes along $u+v=0$. Rotating the light rotates the weak band.
The quadratic term contains both second harmonics and mixed frequencies
$k_A\pm k_B$. Before blur, the amplitude of the 2A term at second order
is $\rho c a^2 |k_A|^2/4$. The mixed term is proportional to
$ab(k_A\cdot k_B)$ and vanishes for orthogonal vectors at this order.
The 2A peak persists even then. Doubling A can approximately quadruple the
false shading component at small slopes.

A zero in the linear response does not prove that B is invisible to every
nonlinear inverse. In particular, mixed frequencies can depend on its
phase. This atlas measures four specific estimators.

## Measurement contract

- Each trial uses a 32 × 32 periodic tile, unit pixel pitch, directional
  light at 45° tilt, azimuth 0°, 30°, 45°, 75°, 85° or 90°, and albedo 0.6.
  The renderer sums both analytic gradients **before** shading.
- A separable periodic [1, 4, 6, 4, 1]/16 filter blurs the point samples.
  Independent Gaussian read noise has SD 0.00125. This is a separate sensor
  model from the [single-mode sweep](recoverability-atlas.md). Its success
  rates should be compared within this report.
- For each B vector and trial, counter-based streams assign two random phases
  and one noise field. Both exposures share B and noise. Heights and lights
  reuse the draws to support paired comparisons. The 100 trials within a
  cell use distinct draws.
- The [2D FFT](../bench/reconstruction/spectrum.zig) visits 480 unique
  non-DC bins after excluding Nyquist axes and conjugate duplicates.
  Search takes the two strongest by measured power, or one for B alone.
  Known uses the supplied vectors. Cancellation subtracts the fitted
  dominant wave before the second search. Joint refinement fits both waves
  together and tests opposite signs at a directional null. All assume calibrated light, blur,
  constant reflectance and integer periodicity.
- Given normalized complex intensity coefficient $D=2\,\mathrm{FFT}(I)_k/32^2$,
  each estimate is $-iD/[\rho (L\cdot k)H(k)]$ with
  $H(k)=\cos^4(k_x/2)\cos^4(k_y/2)$. A directional factor below
  $10^{-12}$ in absolute value yields an abstention.
- A mode hits when its bin is present, its gain is in [0.8, 1.2] and its
  absolute wrapped phase error is at most 15°. Abstentions miss. A joint
  hit requires both in the same trial. A cell passes with at least 90 of
  100 joint hits. The intervals are descriptive and pointwise.
- Lost and gained count paired changes in B success out of all 100 trials.
  Their difference equals solo B hits minus mixed B hits. Search diagnostics
  in the CSV are shared across all four estimator rows. A two-mode search gets
  a second candidate slot in the mixture, so gains may reflect that change.

## Outputs and limits

Each run writes a manifest, summary CSV, raw trial JSONL and standalone
report under `zig-out/reconstruction/crossed-*`. Each JSONL record stores
the condition, zero-based trial index, phases, fitted complex coefficients
and selected vectors. The report shows trial one and, when available, the
first search loss for B. The latter is selected to illustrate a failure.
Only the display uses contrast scaling, clipping and 8-bit intensity.

These are calibrated, on-grid periodic modes. Localized features,
off-grid spectral leakage, shadows, varying materials and unknown
illumination remain open. The tests measure signed mode recovery. General photographic reconstruction remains untested.
