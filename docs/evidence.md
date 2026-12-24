# What can one photograph establish?

A critical reading of the literature for Relief. The central distinction is
between **detecting a shading variation**, **recovering its signed shape**
and **proving the variation comes from shape**. Each requires more information
than the previous one. Here “one image” counts the exposures used at inference.
Lighting calibration, material knowledge and independent depth each count as
additional information and must be disclosed.

## 1. Limits that survive infinite resolution

Consider an orthographic height graph under distant diffuse illumination.
For a measured positive image $I$ and any candidate surface with positive
shading $S$, set $\rho=I/S$. Whenever this lies in the allowed material range,
that surface reproduces the image. There are infinitely many such surfaces
around a solution with reflectance strictly inside its bounds. Smooth
perturbations can be arbitrarily small. More pixels alone cannot remove this
ambiguity. The [executable example](evaluation.md) includes a physical flat
alternative for every corrugation.

Even constant reflectance leaves exact symmetries. With a frontal directional
source the image is proportional to $1/\sqrt{1+\|\nabla z\|^2}$. The
gradient magnitude is available given radiometric calibration, but $z$ and
$-z$ have the same image. Under unknown oblique lighting, reversing both
the height and lateral light components also preserves the image. Integrability
cannot break these symmetries because both alternatives are surfaces.

[Belhumeur, Kriegman and Yuille, The Bas-Relief Ambiguity](https://vision.ucsd.edu/sites/default/files/publications/pdfs/The%20Bas-Relief%20Ambiguity%202_0.pdf)
establish a related, stronger ambiguity under uncalibrated distant illumination.
An orthographic height transformation $z'=az+bx+cy$ for positive $a$ can
be compensated by changes in lighting and reflectance under their assumptions.
This family persists across multiple unknown lights. It is only a subset
of the freedom available in one image. Fitting a plane or matching a depth
histogram can hide these errors in evaluation.

[Prados and Faugeras, Shape From Shading: A Well-Posed Problem?](https://perception.inrialpes.fr/Publications/2005/PF05a/prados-faugeras-cvpr2005.pdf)
show how changing the physics changes uniqueness. A perspective camera,
a source at the optical center and inverse-square attenuation introduce
distance directly into brightness. Their viscosity solution results depend
on the model and boundary conditions. A calibrated flash mode merits separate
study. Guessing focal length for a daylight photograph does not supply
the missing attenuation measurement.

## 2. Where positive results come from

| Study | Evidence | Consequence for Relief |
|---|---|---|
| [Zhang et al., Shape from Shading: A Survey](https://www.crcv.ucf.edu/papers/shah/99/ZTCS99.pdf), §4.4 | Reviews linear reflectance inversion including Pentland's Fourier approach and its breakdown at large slopes. | Use the directional derivative as a transparent baseline and test nonlinear bias. |
| [Tsai and Shah, Shape from Shading Using Linear Approximation](https://vision.eecs.ucf.edu/papers/shah/94/TSS94A.pdf) | Iteratively linearizes a discrete reflectance equation in depth. | Linearize the actual discrete forward map. Check the Jacobian numerically. |
| [Xiong et al., From Shading to Local Shape](https://arxiv.org/pdf/1310.2916), theorem 2 | For their quadratic patch and nondegenerate observations, known light with nonzero lateral component away from Hessian eigendirections gives uniqueness of the patch parameters. | Sharing a few parameters over pixels can determine local shape. Treat planar patches and aligned illumination as special cases. |
| [Johnson and Adelson, Shape Estimation in Natural Illumination](https://people.csail.mit.edu/kimo/publications/shape/) | Varied, calibrated environmental illumination constrains diffuse shape through a richer orientation-to-color map. | Test whether RGB provides two independent slope derivatives before exploiting color. |
| [Brostow et al., Video Normals from Colored Lights](https://pubmed.ncbi.nlm.nih.gov/21339525/) | Spatially separated colored sources encode different lighting directions in one frame under controlled conditions. | A possible single-exposure capture mode. Check channel mixing and material color first. |

The patch theorem and the one-dimensional sensitivity of a scalar pixel
are compatible. A quadratic surface couples slopes across the patch, so
the Jacobian rows need not be parallel in parameter space. A free depth
at every location removes much of that coupling. A useful competing
estimator would fit five parameters per patch, two slopes and three
symmetric Hessian entries, with depth offset omitted. Compare singular values
and held-out pixel errors across patch radii. Large patches improve noise
averaging until the quadratic approximation erases the feature of interest.

### What the reported numbers mean

In [Johnson and Adelson, §4.1](https://citeseerx.ist.psu.edu/document?doi=3def4de1c9f2581ce55b14306d0ff1b39b480a09&repid=rep1&type=pdf),
90% of normals across 100 synthetic images were within 10° of ground truth.
The experiment combined ten shapes and ten lighting environments, calibrated
with rendered spheres, under assumptions including constant albedo and
the absence of cast shadows and interreflection. This is strong evidence
for the calibrated case. It is not an accuracy forecast for a phone image.

[Xiong et al., Fig. 13](https://arxiv.org/pdf/1310.2916) used a single measured-light
photograph per relatively diffuse object for inference and twenty exposures
per object for photometric stereo reference geometry. The seven reported
median angular errors for their proposed method span 11.80° to 28.13°.
Reference geometry itself carries photometric assumptions. The two studies
use different conditions and statistics, so the numbers do not rank methods.

Here is why even a good angular score cannot settle our question. A sinusoid
of amplitude 0.05 pitch units and period eight pixels has peak tilt
$\arctan(2\pi\cdot0.05/8)\approx2.25^\circ$. A perfectly flat prediction
misses **every** ridge and stays below 2.25° error throughout. This is why
the evaluation measures signed frequency response and false relief.

## 3. Material, texture and boundaries

[Barron and Malik, Shape, Illumination, and Reflectance from Shading](https://pubmed.ncbi.nlm.nih.gov/26353003/)
formulate joint statistical inference. Their use of statistical priors is
an important distinction for a training-free library. Adopt the explicit
forward model and alternative explanations. Do not assume that removing
learned priors preserves their performance.

[Liao et al., Non-parametric Filtering for Geometric Detail Extraction and Material Representation](https://openaccess.thecvf.com/content_cvpr_2013/papers/Liao_Non-parametric_Filtering_for_2013_CVPR_paper.pdf)
separate albedo, broad shading and shading detail. The last component can
contain material effects. It is a useful comparison for appearance extraction.
Turning that residual directly into displacement would assume its physical
cause, scale and sign.

[Verbin and Zickler, Toward a Universal Model for Shape From Texture](https://openaccess.thecvf.com/content_CVPR_2020/papers/Verbin_Toward_a_Universal_Model_for_Shape_From_Texture_CVPR_2020_paper.pdf)
discuss classical assumptions such as repeated elements and stationarity
before introducing a learned approach. For Relief, a known weave or repeated
tile could supply independent foreshortening constraints. An arbitrary oriented
pattern might simply be printed that way. A structure tensor describes
image orientation, and an intensity Hessian describes image curvature.
Neither directly measures the corresponding surface quantity.

An occlusion contour can locate a boundary and sometimes constrain ordering.
It generally leaves the size of the depth jump unknown. A silhouette of a
smooth surface provides a grazing-normal constraint under known projection.
A printed contour provides neither. Begin with explicit cuts and evaluate
automatic boundary inference separately.

## 4. Reconstructing a coherent field

[Quéau, Durou and Aujol, Normal Integration: A Survey](https://arxiv.org/abs/1709.05940)
derive the projection-dependent normal equations. Their companion paper
[Variational Methods for Normal Integration](https://arxiv.org/abs/1709.05965)
examines free boundaries, irregular domains and discontinuities.
A curl-free gradient field need not integrate globally around a hole unless
its circulation also vanishes. Optimizing one scalar field directly enforces
loop consistency. It also avoids introducing an artificial periodic seam.

[Yu, Yeung, Tai and Lin, Shading-Based Shape Refinement of RGB-D Images](https://openaccess.thecvf.com/content_cvpr_2013/papers/Yu_Shading-Based_Shape_Refinement_2013_CVPR_paper.pdf)
use partial geometry to constrain lighting, materials and shape. Their
limitations include spatially varying illumination and noisy color. This
is a compelling second operating regime. Including seed depth in a
single-image benchmark would overstate what the photograph supplies.

## 5. Implications for the intended level of detail

[Miangoleh et al., Boosting Monocular Depth Estimation](https://openaccess.thecvf.com/content/CVPR2021/papers/Miangoleh_Boosting_Monocular_Depth_Estimation_Models_to_High-Resolution_via_Content-Adaptive_Multi-Resolution_CVPR_2021_paper.pdf)
combine global and local predictions across scales using learned components.
[ZoeDepth](https://arxiv.org/abs/2302.12288) learns relative and metric
depth across datasets. These are useful references for desired appearance
and context. A pyramid alone cannot reproduce learned object size, distance
or semantic ordering. Nor does sharpening a depth boundary establish
microgeometry inside the object.

The strongest first target is **directional recovery of shallow relief**
on a diffuse patch with constrained albedo and light. Next compare the
quadratic patch model against the dense variational baseline. Then remove
one piece of calibration at a time and plot the loss of recoverable bandwidth.
Keep painted twins in every round. A method that fails those controls may
still be useful for artistic displacement, but its output needs that label.
