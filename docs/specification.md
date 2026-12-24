# Relief mathematical specification · draft 0.1

The target is the visible surface over a masked image domain. The reference
problem is a single linear exposure of a diffuse patch. The reference solver
is a proposed baseline. The [controlled experiment](evaluation.md)
and [recoverability atlas](recoverability-atlas.md) exercise restricted models. Equations below are design choices and derivations
for Relief. See the [evidence review](evidence.md) for their motivation.

## 1. Input contracts

| Regime | Given | Meaning of output |
|---|---|---|
| Calibrated | One image, mask, reflectance, distant light, camera model | Conditional shape in a declared gauge |
| Blind | One image, explicit candidate materials and lights or documented defaults | Alternative regularized hypotheses and disagreement |
| Refinement | Either regime plus independently supplied depth observations and uncertainties | Shape conditional on those additional observations |

Reference input is a finite scalar linear intensity plane. For linear RGB under
achromatic illumination, use a declared linear combination and matching albedo.
Do not count proportional channels as independent orientation measurements.
Record any inverse transfer curve, exposure normalization, noise standard
deviation, camera intrinsics, pixel spacing, masks and assumptions. Unknown
tone mapping invalidates calibrated amplitude claims.

Require finite positive spacings and noise scales, nonnegative reflectance and
light intensity, and positive focal lengths for perspective. Reject nonpositive
perspective anchors. Mark saturated pixels, suspected cast shadows, specular
regions and missing observations separately from holes in the geometry.
A masked observation can still have a surface underneath it.

## 2. Coordinates and gauge

Image axes point right and down. Camera $Z$ points away from the viewer.
Normals face the camera. The light direction points from surface to source,
$\ell=(l_x,l_y,-l_z)$, with unit length. In orthographic coordinates,

$$
X=(x,y,z),\qquad n=\frac{(z_x,z_y,-1)}{\sqrt{1+z_x^2+z_y^2}}.
$$

Use the same units for lateral distance and depth. Without magnification
calibration one lateral pixel pitch is a convenient unit for square pixels.
Adding a constant to depth on an isolated component leaves shading unchanged.

For a calibrated pinhole camera use undistorted normalized coordinates
$x=(u-c_x)/f_x$, $y=(v-c_y)/f_y$, ray $r=(x,y,1)$ and
$X=Zr$. Set $s=\log(Z/Z_*)$ for an arbitrary positive reference $Z_*$.
Taking the negative cross product of the two tangents gives

$$
m=(s_x,s_y,-1-xs_x-ys_y),\qquad n=m/\|m\|,\qquad
\nabla s=-\frac{(n_x,n_y)}{n\cdot r}.
$$

Thus a constant shift of $s$ multiplies all distances by a common factor.
For orthography use $s=z$ and $r=(0,0,1)$ in the inverse gradient formula.
Normals with near-zero $|n\cdot r|$ give unstable inverse gradients.
The perspective extension requires camera intrinsics. Treating log depth as
ordinary height would distort both amplitude and normals.

Use a zero area-weighted mean of $s$ on each unanchored connected component.
This fixes a reporting convention only. Extra shape ambiguities may remain.
A gauge does not establish relative depth between disconnected objects.

## 3. Forward model

For a single directional source use the normalized diffuse image model

$$
F_i(s)=\rho_i[b+E\max(0,n_i(s)\cdot\ell)],\qquad
y=P F(s)+\epsilon.
$$

Here $b$ is ambient fill, $E$ is source strength, and reflectance $\rho$
absorbs the radiometric convention. $P$ denotes the known linear observation
operator, including blur and sampling. Default to identity and declare this
approximation. Never smooth across unknown image support without recording a
boundary convention. Discard data rows whose optical footprint intersects
unmodeled radiance. A cut in the geometry does not stop optical blur.

This model excludes mutual illumination, cast shadows and view-dependent
reflection. The clamp represents attached shadow only. In an inactive region
use zero shading derivative, including at the kink by convention. Never infer
that unexplained darkness implies a hole.

## 4. Which detail is measured?

On a locally planar, lit, orthographic patch let $p=\nabla z$ and
$R(p)=(l_z+\ell_{xy}\cdot p)/\sqrt{1+\|p\|^2}$. Its slope sensitivity is

$$
a=\rho E\left(\frac{\ell_{xy}}{d}-
\frac{(l_z+\ell_{xy}\cdot p)p}{d^3}\right),\qquad d=\sqrt{1+\|p\|^2}.
$$

With frozen coefficients and shift-invariant optics, a small height perturbation
at angular spatial frequency $k$ produces the first-order response

$$
\delta Y(k)=iH(k)(a\cdot k)\delta Z(k).
$$

This is a continuous local approximation. For sampled operators substitute
the actual difference symbols and account for aliasing. At a frontal patch
under frontal light $a=0$. Under oblique light the transverse frequency is
still invisible to first order. For a known nonzero mode, white noise of
standard deviation $\sigma$ and $N$ orthogonal sinusoidal samples, a
$q$-standard-deviation amplitude threshold is

$$
A_{\min}=\frac{q\sigma\sqrt{2/N}}{|H(k)|\,|a\cdot k|}.
$$

The formula presumes known phase, material, illumination and local base slope.
A zero denominator indicates loss of linear sensitivity. Higher-order terms
can carry other information. A single grayscale observation has rank at most
one in two unconstrained slope components at a point. Spatial coupling and
boundary data change the problem.

For independent color responses stack slope derivatives as rows of $M$.
With channel covariance $C$ positive definite, the local information matrix
is $M^T C^{-1}M$. Rank two permits local slope inversion to first order.
Unknown per-channel albedos can consume all of that information.

More generally, whiten a candidate height mode's image derivative $j$ and the
nuisance Jacobian $U$ for allowed albedo and lighting changes. Least squares
elimination gives the residual information

$$
\mathcal I=\|(I-UU^+)j\|^2.
$$

Use rank-revealing QR or SVD on small patches, never form the dense projector.
Include other unknown shape modes in $U$ when testing an individual mode
against them. A free scalar albedo at every lit pixel with identity optics
spans the entire scalar data space. Information then vanishes regardless
of image sharpness. Fixing albedo by regularization supplies a prior.
Report the conditioning assumptions with any sensitivity value.

## 5. Reference variational problem

Construct a grid graph of valid surface samples with user-declared cuts
removing edges. At each pixel take the forward neighbor difference divided by
axis spacing, falling back to the backward difference with the same derivative
orientation. If either axis is unavailable omit that normal and its radiance
constraint. Let $D$ collect the two derivatives. Let $G$ contain each valid
positive-axis edge difference once. Define $K$ by second differences on
intact collinear triples and mixed differences on complete uncut cells,
weighted by $\sqrt{2}$ for the mixed entry. Divide by squared spacing or
the product of spacings as appropriate. Omit incomplete stencils.
Use actual transpose scatter operations at boundaries.

For fixed photometric parameters minimize

$$
\begin{aligned}
J(s)={}&\sum_{i\in V}\phi_\delta((PF(s)-y)_i/\sigma_i)
+\tfrac12\|W^{1/2}(Bs-t)\|^2\\
&+\tfrac{\lambda}{2}\|Ks\|^2+
\tfrac{\eta}{2}\|Gs\|^2,\\
\phi_\delta(u)={}&\delta^2(\sqrt{1+(u/\delta)^2}-1).
\end{aligned}
$$

$V$ contains valid observations. $B$ selects anchored pixels, $t$ stores
observations in the same depth variable, and $W$ contains inverse variances
in that variable. Omit anchors in single-image mode. Use $\delta>0$,
$\lambda\ge0$, $\eta>0$. The small slope penalty stabilizes affine and
poorly observed modes but biases slopes toward zero. Expose all three
parameters and record them with results. The sums define a discrete
objective on the target grid. Recalibrate weights when units change.
Coarser levels provide initialization only.

For a periodic flat patch with equal noise and quadratic data loss, denote
the linearized forward symbol by $L$, and the penalty symbol by
$Q=\lambda\|K(k)\|^2+\eta\|G(k)\|^2$. Without anchors the predicted gain is

$$
T(k)=\frac{|L(k)|^2}{|L(k)|^2+\sigma^2 Q(k)}.
$$

This separates attenuation introduced by our estimator from optical loss.
The gauge removes DC. Positive regularization can yield an invertible system
even with no data sensitivity.

## 6. Numerical procedure

1. Validate inputs, label connected components and build stencils. Remove
   unobservable components with neither data nor anchors from measured output.
2. Initialize at zero or an interpolated anchor field. Include opposite
   nonflat starts for frontal light, where a flat start is stationary.
   A reference pair is $\pm c[(x-\bar x)^2+(y-\bar y)^2]$ with $c$
   chosen for peak slope 0.05. Project to the gauge. Record starts.
3. Write $r_d$ for standardized data residuals and $A$ for their Jacobian.
   For $n=m/\|m\|$, use $dn=(I-nn^T)dm/\|m\|$.
   Orthographic $dm=(D_x h,D_y h,0)$ for increment $h$.
   Perspective adds third entry $-xD_xh-yD_yh$. Apply lighting, optics
   and noise scaling in order. Reverse the order for the adjoint.
4. Set $R_{ii}=1/\sqrt{1+(r_{d,i}/\delta)^2}$. Solve the damped
   Gauss–Newton system in the gauge subspace using matrix-free preconditioned
   conjugate gradients with a positive diagonal preconditioner.

$$
(A^TRA+B^TWB+\lambda K^TK+\eta G^TG+\mu I)h=-\nabla J(s).
$$

5. Project both sides and preconditioned vectors onto the free subspace.
   Start with positive damping. Backtrack by halving until the true objective
   satisfies Armijo decrease with coefficient $10^{-4}$. Increase damping
   after rejection. Never accept nonfinite states. Reference limits are 200
   inner steps, relative linear residual $10^{-5}$, 20 halvings and 100
   outer iterations. Stop at projected gradient norm below $10^{-6}$ times
   the larger of one and its initial norm. Return explicit stalled, iteration
   limit or numerical failure status otherwise. These are starting tolerances.
6. Keep competing solutions and their data costs separate from penalty costs.
   A converged local solution carries no global uniqueness guarantee.

For fixed bounded stencils a Jacobian product costs linear work and storage.
Iteration counts depend on conditioning. Start with double precision for
verification. Test adjoint identities, finite differences away from shadow
kinks, constant and tilted planes, perspective round trips, holes, component
gauges and zero-sensitivity cases before optimizing in Zig.

## 7. Blind baseline and output contract

A reproducible uncalibrated baseline uses identity optics, orthography,
$E=1$, $b=0$, constant $\rho=1$ and linear intensities on a declared
scale. Enumerate light tilts 30°, 45°, 60° from the viewing direction
at azimuths every 45°, plus frontal lighting. This arbitrary bank defines
conditional hypotheses. It cannot establish that a scene is diffuse or
uniformly painted. A caller may supply a different bank. Preserve light
reversal pairs even when one optimization stalls. Report missing trials.

Return depth variable and gauge metadata, unit normals derived from that same
field, validity flags, component labels, residuals, solver status and assumptions
for each retained hypothesis. For a single preview choose minimum objective
with stable input-order tie breaking. Flag competing signs and report the
range of predicted slopes over fits consistent with a declared noise tolerance.
Keep data sensitivity, model residual and hypothesis spread separate. None
is a calibrated probability. If blind hypotheses disagree on sign, abstain
from claiming signed relief there. Agreement within a limited bank cannot
exclude painted texture.

Refinement adds the anchor term only. For independent normal integration
replace the photometric term with a weighted squared residual of $Ds$ against
the ray-based inverse gradients in section 2. This gives a linear problem.
Exclude grazing rays and never assign independent evidence to normals
computed from the same fitted depth.
