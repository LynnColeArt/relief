"""Compare paired surface labels, check order and encode normalized spectral RGB."""

import cv2 as cv
import numpy as np
from persistent_edges import restore

LUMA = np.array([0.299, 0.587, 0.114])


def overlap(a, b):
    """Dice for each co-occurring pair of regions, independent of ID numbering."""
    n = int(b.max()) + 1
    pair = a.astype(np.int64) * n + b
    keys, idx, area = np.unique(pair.ravel(), return_inverse=True, return_counts=True)
    size = np.bincount(a.ravel())[keys // n] + np.bincount(b.ravel())[keys % n]
    return (2 * area / size)[idx].reshape(a.shape)


def sides(field, axis, r):
    oriented = field.swapaxes(0, axis)
    i = np.arange(len(oriented) - 1)
    return tuple(
        oriented[j].swapaxes(0, axis)
        for j in (np.maximum(0, i - r), np.minimum(len(oriented) - 1, i + 1 + r))
    )


def local_overlap(a, b):
    """Local Dice on a 5x5 stencil. Fragmented regions may still match locally."""
    shared = np.zeros_like(a, dtype=np.uint8)
    size = np.zeros_like(shared)
    h, w = a.shape
    aa, bb = np.pad(a, 4, mode="edge"), np.pad(b, 4, mode="edge")
    for i in range(0, 9, 2):
        for j in range(0, 9, 2):
            x = aa[i : i + h, j : j + w] == a
            y = bb[i : i + h, j : j + w] == b
            shared += x & y
            size += x
            size += y
    return 2 * shared / size


def pair_votes(levels, local=False):
    fine = levels[512][0]
    h, w = fine.shape
    result = []
    for axis in (0, 1):
        a, b = sides(fine, axis, 2)
        result.append((a != b).astype(np.uint8))
    for side in (256, 384):
        other = cv.resize(
            levels[side][0].astype(np.int32),
            (w, h),
            interpolation=cv.INTER_NEAREST_EXACT,
        )
        match = (
            local_overlap(fine, other) >= 0.60
            if local
            else overlap(fine, other) >= 0.25
        )
        for axis, count in enumerate(result):
            a, b = sides(other, axis, 2)
            ok1, ok2 = sides(match, axis, 2)
            count += (count > 0) & (a != b) & ok1 & ok2
    return result


def signed_gate(votes, surface, base):
    """Withhold a jump contradicted by the broad ordering at two distances."""
    smooth = cv.GaussianBlur(base, (0, 0), 2)
    result = []
    for axis, count in enumerate(votes):
        sign = np.sign(np.diff(surface, axis=axis))
        reject = np.ones(sign.shape, bool)
        for radius in (4, 9):
            a, b = sides(smooth, axis, radius)
            reject &= (b - a) * sign < -0.025
        result.append(np.where(reject, 0, count))
    return result


def encode(depth, color):
    """Keep display luma equal to white-near depth, reducing chroma at gamut limits."""
    mono = depth[..., None]
    chroma = color - (color @ LUMA)[..., None]
    low = cv.GaussianBlur(chroma, (0, 0), 6)
    high = chroma - low

    def fit(c):
        # Scale all three channels together so neither hue nor luma shifts.
        headroom = np.where(c > 0, 1 - mono, mono)
        gain = np.minimum(1, (headroom / np.maximum(abs(c), 1e-12)).min(-1))
        return (mono + gain[..., None] * c).clip(0, 1)

    return {"luma": fit(chroma), "detail": fit(high), "hybrid": fit(0.25 * low + high)}


def owned(maps, levels):
    base, surface = maps["single"], maps["surface"]
    votes = signed_gate(pair_votes(levels, local=True), surface, base)
    return restore(base, surface, votes, limit=0.035)
