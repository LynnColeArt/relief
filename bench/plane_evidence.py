"""Conservative evidence for a frontoparallel plane in rectified stereo."""

import cv2 as cv
import numpy as np


def evidence(left, right):
    """Use tracked corners, without the depth hypothesis or fixture labels."""
    if left.shape != right.shape:
        raise ValueError("Expected registered equal-size frames")
    a, b = (cv.cvtColor(im, cv.COLOR_RGB2GRAY) for im in (left, right))
    p = cv.goodFeaturesToTrack(a, 1500, 0.003, 6)
    if p is None:
        return "unknown", 0, 0, None, None
    args = {"winSize": (15, 15), "maxLevel": 3}
    q, ok, _ = cv.calcOpticalFlowPyrLK(a, b, p, None, **args)
    back, valid, _ = cv.calcOpticalFlowPyrLK(b, a, q, None, **args)
    keep = (ok & valid).ravel().astype(bool)
    keep &= np.linalg.norm((back - p)[:, 0], axis=1) < 0.6
    keep &= abs((p - q)[:, 0, 1]) < 0.6
    x, y = p[keep, 0].T
    cells = len(np.unique((x * 4 // a.shape[1]) + 4 * (y * 4 // a.shape[0])))
    n = int(keep.sum())
    if n < 40 or cells < 8:
        return "unknown", n, cells, None, None
    disparity = (p - q)[keep, 0, 0]
    shift = float(np.median(disparity))
    residual = float(np.quantile(abs(disparity - shift), 0.95))
    if residual > 0.6:
        state = "variable"
    elif shift < 1:
        state = "unknown"
    else:
        state = "plane"
    return state, n, cells, shift, residual


def predict(depth, left, right=None, *, baseline=False):
    info = (
        ("unknown", 0, 0, None, None)
        if right is None or not baseline
        else evidence(left, right)
    )
    residual = zscore = None
    if info[0] == "plane":
        residual, zscore = local_residual(left, right, info[3])
        if zscore > 7:
            info = ("disputed", *info[1:])
    # Preserve the arbitrary depth origin. Only relative order is observable here.
    result = np.full_like(depth, np.median(depth)) if info[0] == "plane" else depth
    return result, dict(
        zip(("state", "tracks", "cells", "shift", "p95"), info),
        worst_patch=residual,
        peak_z=zscore,
    )


def local_residual(left, right, shift):
    """Worst local photometric disagreement after rectified plane alignment."""
    height, width = left.shape[:2]
    if shift >= width - 8 or height < 7:
        return float("inf"), float("inf")
    warped = cv.warpAffine(
        right, np.float32([[1, 0, shift], [0, 1, 0]]), (width, height)
    )
    error = cv.absdiff(left, warped)[:, int(np.ceil(shift)) :].mean(axis=2)
    # Coherent signed shifts survive averaging. Independent sensor noise
    # tends to cancel. Use robust per-channel scale with a small floor.
    delta = (left.astype("f") - warped)[:, int(np.ceil(shift)) :]
    means = cv.blur(delta, (7, 7))[3:-3, 3:-3]
    deviation = abs(means - np.median(means, axis=(0, 1)))
    sigma = np.maximum(0.25, 1.4826 * np.median(deviation, axis=(0, 1)))
    return float(cv.blur(error, (7, 7)).max()), float((deviation / sigma).max())
