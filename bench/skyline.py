"""G30–31. Exposure normalization and connected skyline tracking at 512 px."""

import numpy as np
from channel_lab import strata
from diffusion_score import smooth


def normalize(y):
    # Use a smooth column white to retain local contrast at distant edges.
    white = smooth(np.quantile(y, 0.95, axis=0)[None], 20)
    scaled = (y / np.maximum(white, 0.05)).clip(0, 1.15)
    # Anchor the upper quarter without brightening a noisy foreground.
    mid = np.clip(np.median(scaled[: len(y) // 4]), 0.05, 0.95)
    exponent = np.clip(np.log(0.75) / np.log(mid), 0.5, 2.0)
    # A uniform upper quarter has no usable tone curve information.
    if np.std(scaled[: len(y) // 4]) < 0.01:
        exponent = 1.0
    return np.minimum(0.85 * scaled**exponent, 1.0)


def path(score):
    """Maximize total evidence minus vertical travel. No wrapped transitions."""
    h, w = score.shape
    back = np.empty((h, w), np.int8)
    cost = score[:, 0]
    for x in range(1, w):
        p = np.pad(cost, 1, constant_values=-np.inf)
        candidates = np.stack((p[:-2] - 0.15, cost, p[2:] - 0.15))
        back[:, x] = candidates.argmax(0) - 1
        cost = score[:, x] + candidates.max(0)
    result = np.empty(w, int)
    result[-1] = cost.argmax()
    for x in range(w - 1, 0, -1):
        result[x - 1] = result[x] + back[result[x], x]
    return result


def register(y):
    a = normalize(y)
    traces = strata(a)
    if traces is None:
        return None
    front = traces[1]
    row = np.arange(len(y))[:, None]
    # Saturate strong distractors. Favor persistent falls into smoother
    # terrain above the first textured foreground.
    drop = sum(
        np.clip(-s * np.gradient(smooth(a, s), axis=0) / 0.04, 0, 1) for s in (1, 3, 6)
    )
    band = (row < front - 8) & (row > front - len(a) * 0.25)
    score = np.where(band, drop, -10.0)
    ridge = path(score)
    evidence = score[ridge, np.arange(len(ridge))]
    if np.any(evidence < 0) or (evidence > 1).mean() < 0.55:
        return None
    return ridge, front


def guide(local, traces):
    ridge, front = traces
    row = np.arange(len(local))[:, None]
    # Keep the sky quiet. Give the mountain face a continuous ramp
    # instead of a thin, flat strip with two parallel edges.
    sky = smooth((row < ridge).astype(float), 1.0)
    far = smooth((row < front).astype(float), 4.0)
    slope = np.clip((row - ridge) / np.maximum(front - ridge, 1), 0, 1)
    mountain = 0.39 + 0.17 * slope + 0.3 * (local - smooth(local, 5))
    return ((1 - far) * local + far * ((1 - sky) * mountain + sky * 0.07)).clip(0, 1)
