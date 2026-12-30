"""Single north-up image. Estimate global and smoothly varying horizontal light."""

import numpy as np
from basin_graph import standard
from diffusion_score import smooth


def orientation(a, radius):
    # Dominant gradient axis has a 180-degree ambiguity. Choose southern half.
    dy, dx = np.gradient(smooth(a, 2))

    def pool(v):
        return smooth(v, radius) if radius else v.mean()

    c = pool(dx * dx - dy * dy)
    s = pool(2 * dx * dy)
    theta = 0.5 * np.arctan2(s, c)
    theta = np.where(theta < 0, theta + np.pi, theta)
    return np.clip(theta, 0.55, np.pi - 0.55)


def integrate(a, theta):
    # Regularized least squares for directional shading. Remove the DC component.
    f = standard(smooth(a, 1.3))
    pad = 48
    fx, fy = [
        np.pad(-f * v, pad, mode="reflect") for v in (np.cos(theta), np.sin(theta))
    ]
    kx = np.fft.rfftfreq(fx.shape[1])[None, :] * 2 * np.pi
    ky = np.fft.fftfreq(fx.shape[0])[:, None] * 2 * np.pi
    spec = -1j * (kx * np.fft.rfft2(fx) + ky * np.fft.rfft2(fy))
    surface = np.fft.irfft2(spec / (kx * kx + ky * ky + 0.038**2), s=fx.shape)
    return standard(surface[pad:-pad, pad:-pad])


def hypotheses(a):
    theta = orientation(a, None)
    field = orientation(a, 28)
    return {
        "south": integrate(a, np.pi / 2),
        "global": integrate(a, theta),
        "local": integrate(a, 0.4 * theta + 0.6 * field),
    }
