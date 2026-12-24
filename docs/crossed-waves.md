# Recoverability atlas II · Crossed waves

What happens to a weak diagonal ripple when we add a much taller corrugation?
This [Zig experiment](../bench/reconstruction/crossed.zig) tests 143 placements
of that ripple in the 2D frequency plane. Each trial is paired with the
ripple alone. The estimator sees only one exposure at a time.

```sh
zig build crossed -Doptimize=ReleaseFast -- --seed 41
```

Open the printed HTML path. Select **Show first B loss in search**.
Then switch to **Known wave vectors** while looking at the same trial.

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
phase. This atlas measures two specific estimators.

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
  Known uses the supplied vectors. Both assume calibrated light, blur,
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
  in the CSV are shared across both estimator rows. A two-mode search gets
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
