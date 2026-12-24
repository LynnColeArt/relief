# Measuring actual detail

A geometric feature counts as recovered when its **location, sign and amplitude**
agree with independent geometry at the claimed spatial scale. High contrast,
low rendering error and attractive relighting are insufficient. Two incompatible
surfaces can explain exactly the same pixels.

## A reproducible one-dimensional slice

[The Zig test](../experiments/corrugation.zig) evaluates a surface constant
along the second axis. Depth increases away from the camera. Set

$$
z_j=A\cos(\omega j),\quad p_j=-A\omega\sin(\omega j),\quad
I_j=\rho\frac{l_z+l_x p_j}{\sqrt{1+p_j^2}}.
$$

Here $l_z$ denotes the positive **toward-camera** light component. Set
$A=0.05$, $\rho=0.6$, $l_z=1/\sqrt{2}$ and $l_x=l_z\cos\theta$.
The unused lateral light component is $l_z\sin\theta$. The azimuth is
measured from the direction of height variation, perpendicular to ridge lines.
Sampling pitch is one. Slopes are analytic, not differences of sampled depths.

Use 256 periodic samples with an integer number of cycles. Filter the sampled
radiance with the centered kernel $[1,4,6,4,1]/16$. Its response is
$H=\cos^4(\omega/2)$. This discrete example omits pixel integration,
demosaicing and other camera processing. Add independent zero-mean noise
of standard deviation 0.005 in linear intensity units **after** filtering.
The code computes the noise moments analytically without sampling random noise.

Project the observation $y$ onto the known phase. For $N=256$ and nonzero gain,

$$
C=-\frac{2}{N}\sum_j y_j\sin(\omega j),\quad
g=\rho l_x\omega H,\quad
\widehat A=C/g,\quad
\mathrm{sd}(\widehat A)=\frac{0.005\sqrt{2/N}}{|g|}.
$$

Orthogonality gives the variance since the squared sines sum to $N/2$.
The even part of the radiance cancels by reflection. The mean estimate is
the true amplitude times a weighted average of the inverse slope normalization,
with weights proportional to squared sine. Consequently the ratio lies in
$[1/\sqrt{1+(A\omega)^2},1]$. The test checks these bounds and the filter gain.

| Period in pixels | Mean estimate at 0° | SD at 0° | SD at 75° |
|---:|---:|---:|---:|
| 4 | 0.049846 | 0.002653 | 0.010249 |
| 8 | 0.049971 | 0.001820 | 0.007034 |
| 16 | 0.049993 | 0.002867 | 0.011076 |
| 32 | 0.049998 | 0.005409 | 0.020897 |
| 64 | 0.050000 | 0.010662 | 0.041193 |

At eight pixels the three-standard-deviation amplitude is about 0.00546
under favorable lighting. That threshold concerns one prespecified coefficient.
Searching unknown frequencies, phases and locations introduces multiple testing.
A local estimate spanning fewer cycles has less support. A sensor with correlated
noise requires propagating its covariance through the projection.

Three effects matter here.

1. Shorter periods increase slope at fixed height until blur suppresses contrast.
   Eight pixels happens to win this sweep. Changing the filter changes the result.
2. At 90° the fundamental vanishes. The even response contains slope magnitude
   information, yet changing the sign of the entire profile leaves every pixel
   identical, even before filtering.
3. For every tested profile, a flat surface painted with reflectance $I_j/l_z$
   lies within the physical range and reproduces all samples. Filtering preserves
   equality. Without a material constraint even a very precise estimate can be false.

## Validation plan for a future estimator

Keep the forward renderer independent of the inverse stencil. Supersample analytic
surfaces, integrate over pixels, then vary blur, shot noise, read noise, clipping
and quantization. Record camera, illumination, random seed, radiometry, masks,
solver settings, source revision and precision. Separate parameter selection
from held-out surfaces and lighting. Blind the estimator to all undeclared inputs.

| Family | Controlled change | Failure exposed |
|---|---|---|
| Sinusoid and chirp | Period 3–128 px, phase, azimuth, slope, blur | Gain, aliasing, sign, frequency leakage |
| Sphere, saddle, cylinder | Curvature and view | Flips, branch choice, perspective bias |
| Thin ridge and crease | Width, contrast, curvature | Localization and smoothing |
| Painted plane | Text, grayscale stripes, colored checks | False relief on albedo edges |
| Paired identical images | Flat paint versus true corrugation | Overstated identifiability |
| Two separated sheets | Gap, mask holes, T junctions | Depth bleeding and invented offsets |
| Fixed shape | Gloss, shadow, ambient fill, illumination error | Model mismatch |
| Same data, different seed | Opposite signs, different regularizers | Prior dependence |

For each nonzero Fourier truth coefficient $Z_k$, report complex transfer
$T_k=\widehat Z_k/Z_k$ where the hat denotes the estimate. Report magnitude,
phase error and power appearing in absent modes. For aperiodic tests use
identical windowing and masks on both surfaces. For each octave band $B$ report

$$
e_B=\frac{\|B(\widehat z-z)\|_2}{\|Bz\|_2},\qquad
r_B=\frac{\langle B\widehat z,Bz\rangle}{\|B\widehat z\|_2\|Bz\|_2}.
$$

Zero truth energy requires absolute false RMS height and slope. Zero predicted
energy on a nonzero band is a miss with undefined correlation. Remove only
the allowed gauge once per connected component, never rescale each band.
Measure median and 90th percentile normal angle, signed ridge localization error,
and cross-boundary leakage. Report coverage and error together, including
abstentions. Compare with a flat surface, luminance embossing, the linear
directional inverse and, for refinement only, the unchanged seed.

**Proposed reporting rule.** For a given condition call a period resolved when
gain is within 20% of unity and absolute phase error is at most 15° on at least
90% of all trials, counting abstentions as misses. Publish the full curves and
flat-control errors alongside this engineering threshold. Use at least 100
independent noise and phase trials per condition, with binomial intervals.
Report disjoint passing bands if necessary. No real-image cutoff has been measured.

## Real images

1. Start with the [Xiong et al. captures](https://arxiv.org/pdf/1310.2916)
   and [DiLiGenT](https://sites.google.com/site/photometricstereodata/).
   Use exactly one exposure per inference. Keep other exposures out of tuning,
   initialization and light estimation for that object. Score known-light
   and unknown-light experiments separately. Check coordinate conventions,
   linearity, mask registration and reference resolution before scoring.
2. Split by object. Report per-material results, including difficult glossy
   cases. Bootstrap over objects rather than treating pixels as independent.
   Photometric stereo references may share model errors with the estimator.
3. For a physical resolution claim, capture a matte stepped or sinusoidal
   standard with profilometer measurements and a separately printed flat
   control. Calibrate magnification, optical transfer and registration uncertainty.
   Exclude frequencies the reference instrument cannot validate. Convert heights
   to physical units only with lateral calibration and a valid shape model.
4. Publish per-band gains, false relief, angular errors and coverage for each
   input regime. Compare single-image runs separately from runs given a depth
   seed. Never pool calibrated and blind results into one accuracy number.
