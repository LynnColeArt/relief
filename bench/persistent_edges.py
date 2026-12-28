"""Reconstruct short-range depth jumps where segment boundaries recur."""

import cv2 as cv
import numpy as np
from geometry_fit import laplacian
from scipy.fft import dctn, idctn


def support(levels):
    """Count scales voting for a nearby crossing along each image axis."""
    h, w = levels[512][0].shape
    votes = [np.zeros((h - 1, w), np.uint8), np.zeros((h, w - 1), np.uint8)]
    for side in (256, 384, 512):
        ids = levels[side][0]
        labels = cv.resize(
            ids.astype(np.int32), (w, h), interpolation=cv.INTER_NEAREST_EXACT
        )
        for axis, count in enumerate(votes):
            crossed = (np.diff(labels, axis=axis) != 0).astype(np.uint8)
            count += cv.dilate(crossed, np.ones((5, 5), np.uint8))
    return votes


def restore(base, surface, votes, minimum=2, radius=3, limit=None):
    """Fit a short-range correction with reflecting boundaries.

    Leave gradients alone outside supported surface jumps unless a limit
    is requested. Each edge contributes opposite signs to its two endpoints.
    """
    if radius <= 0 or (limit is not None and limit < 0):
        raise ValueError("Expected positive radius and nonnegative gradient limit")
    h, w = base.shape
    rhs = np.zeros_like(base, dtype=float)
    for axis, count in enumerate(votes):
        target = np.diff(surface, axis=axis)
        keep = (abs(target) > 0.08) & (count >= minimum)
        gradient = np.diff(base, axis=axis)
        background = gradient if limit is None else gradient.clip(-limit, limit)
        residual = np.where(keep, target.clip(-0.30, 0.30), background) - gradient
        r = rhs.swapaxes(0, axis)
        change = residual.swapaxes(0, axis)
        r[:-1] -= change
        r[1:] += change
    lap = laplacian(h, w)
    return base + idctn(dctn(rhs, norm="ortho") / (lap + radius**-2), norm="ortho")


def bounded(maps, levels):
    """Keep 512-scale ordering, restoring jumps supported by two scales."""
    return restore(maps["single"], maps["surface"], support(levels), limit=0.035)
