"""Local plane exceptions from registered views on opposite sides of a reference."""

import cv2 as cv
import numpy as np


def translate(a, dx):
    return cv.warpAffine(
        a,
        np.float32([[1, 0, dx], [0, 1, 0]]),
        a.shape[1::-1],
        borderMode=cv.BORDER_REPLICATE,
    )


def costs(left, pair, shifts):
    """Compare a translated reference with each observation on its own grid."""
    a = left.astype("f")
    observations = [im.astype("f") for im in pair]
    for d in shifts:
        errors = []
        for sign, b in zip((-1, 1), observations, strict=True):
            delta = sign * d
            err = np.mean(abs(translate(a, delta) - b), axis=2)
            errors.append(translate(err, -delta))
        # A background point may disappear in one view. A raised surface
        # must explain both views before overriding that background.
        yield np.minimum(*errors) if d == 0 else (errors[0] + errors[1]) * 0.5


def solve(views, shifts):
    """Each entry is (reference, two plane-aligned observations, transpose)."""
    if not views or len(shifts) < 2 or shifts[0] != 0 or np.any(np.diff(shifts) <= 0):
        raise ValueError("Expected observations and increasing shifts starting at zero")
    streams = [costs(left, pair, shifts) for left, pair, _ in views]
    for d, errors in zip(shifts, zip(*streams, strict=True), strict=True):
        aligned = [e.T if v[2] else e for e, v in zip(errors, views, strict=True)]
        if d == 0:
            planes = aligned
            best = np.zeros_like(aligned[0])
            height = np.zeros_like(best)
            continue
        gain = sum(cv.blur(p - e, (5, 5)) for p, e in zip(planes, aligned))
        win = gain > best
        best[win] = gain[win]
        height[win] = d
    height[best < 2] = 0
    height = cv.medianBlur(height, 5)
    # The camera sweep does not cover the outer search margin.
    edge = int(np.ceil(shifts[-1])) + 4
    height[:edge] = height[-edge:] = 0
    height[:, :edge] = height[:, -edge:] = 0
    return height


def refine(height, views, *, confirm=True):
    """Test the dominant positive offset around measured regions in target space."""
    if not np.any(height > 0):
        return height.copy()
    d = float(np.median(height[height > 0]))
    gain = np.zeros_like(height)
    confirmed = np.zeros_like(height, bool)
    for left, pair, vertical in views:
        compatible = np.ones_like(height, bool)
        a = left.astype("f")
        for sign, b in zip((-1, 1), pair, strict=True):
            # At the proposed destination, does the source sample explain
            # the observation better than the stationary print does?
            diff = abs(a - b) - abs(translate(a, sign * d) - b)
            vote = translate(diff.mean(axis=2), -sign * d)
            if vertical:
                vote = vote.T
            gain += vote
            if confirm:
                # Estimate noise on the dominant stationary support.
                compatible &= vote > 1.5 * float(np.median(abs(a - b)))
        confirmed |= compatible
    near = cv.dilate((height > 0).astype("uint8"), np.ones((11, 11), "uint8"))
    candidate = (gain > 6) & (near > 0) & confirmed
    return np.where(candidate, d, height)


def destination(views, shifts):
    """Find one offset directly when the stationary plane is visible behind the layer."""
    if not views or len(shifts) < 2 or shifts[0] != 0 or np.any(np.diff(shifts) <= 0):
        raise ValueError("Expected observations and increasing shifts starting at zero")
    peak = 0
    result = None
    for d in shifts[1:]:
        axes = []
        for left, pair, vertical in views:
            a = left.astype("f")
            votes = []
            for sign, b in zip((-1, 1), pair, strict=True):
                delta = sign * d
                err = abs(a - b) - abs(translate(a, delta) - b)
                vote = translate(err.mean(axis=2), -delta)
                votes.append(vote.T if vertical else vote)
            axes.append(np.minimum(*votes))
        # Both opposing views along one axis must improve on the plane.
        evidence = np.maximum.reduce(axes)
        seed = cv.blur(evidence, (5, 5)) > 3
        score = np.sum(np.maximum(0, evidence - 3) * seed)
        if result is None:
            result = np.zeros_like(evidence)
        if score > peak:
            peak = score
            result = np.where(seed & (evidence > 0), np.float32(d), np.float32(0))
    return refine(result, views)


def compare(views, shifts):
    """Return the reprojection result and a second estimate with fallback."""
    height = solve(views, shifts)
    checked = refine(height, views)
    return checked, checked if height.any() else destination(views, shifts)
