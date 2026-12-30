"""G46–49. Infer broad front asymmetry from internal terrain evidence."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from diffusion_score import smooth
from volume_lab import axis, axis_front
from volume_shape import interior


@dataclass
class Estimate:
    depth: np.ndarray
    lines: np.ndarray
    scores: dict
    status: str


SKEWS = np.arange(-6, 7) / 10


def normals(z):
    dy, dx = np.gradient(z * len(z))
    n = np.stack((-dx, -dy, np.ones_like(dx)), axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def paths(a, mask, side):
    """Link persistent changes of horizontal shading along downhill rows."""
    changes = []
    for sigma in (2, 5):
        g = np.gradient(smooth(a, sigma), axis=1) * side
        changes.append(g)
    g, b = changes
    out = np.zeros_like(a, dtype=np.int8)
    for sign in (-1, 1):
        score = sign * g
        candidates = (
            (score > np.maximum(0.001, np.std(g[mask]) * 0.45)) & (b * sign > 0) & mask
        )
        peaks = candidates & (score == cv.dilate(score, np.ones((1, 11), np.uint8)))
        # Link neighboring detections but retain the original sub-band width.
        grown = cv.dilate(peaks.astype(np.uint8), np.ones((3, 5), np.uint8))
        _, labels, stats, _ = cv.connectedComponentsWithStats(grown)
        keep = stats[:, cv.CC_STAT_HEIGHT] >= max(10, len(a) // 18)
        keep[0] = False
        out[peaks & keep[labels]] = sign
    return out


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return (a @ b) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b))


def solve(a, y, limit=None):
    h, w = a.shape
    prior = axis(y, h)
    blank = np.zeros_like(a, dtype=np.int8)
    if np.median(y) < 0.10 * h or np.median(y) > 0.8 * h:
        return Estimate(prior, blank, {}, "no_skyline")
    mask = interior(y, h)
    if limit is not None:
        mask &= np.arange(h)[:, None] < limit - 10
    mask[:, :10] = mask[:, -10:] = False
    mask[-10:] = False
    if mask.mean() < 0.09 or np.std(a[mask]) < 0.018:
        return Estimate(prior, blank, {}, "weak_signal")
    face = axis_front(y, h)
    x = np.linspace(-1.0, 1.0, w)
    # Infer a single dominant light against the neutral front.
    sample = mask[::4, ::4]
    light = np.linalg.lstsq(
        normals(face)[::4, ::4][sample], smooth(a, 4)[::4, ::4][sample], rcond=None
    )[0]
    light /= max(np.linalg.norm(light), 1e-9)
    lines = paths(a, mask, np.sign(light[0]))
    # Compare both shading and its spatial derivative. The former retains
    # broad tone, the latter is insensitive to a constant brightness offset.
    values = smooth(a, 4)
    derivative = np.gradient(values, axis=1)
    selected = lines != 0
    fit = mask[::3, ::3]

    count = int(selected.sum())

    def compare(z):
        shade = smooth(normals(z) @ light, 4)
        slopes = np.gradient(shade, axis=1)
        return (
            corr(values[::3, ::3][fit], shade[::3, ::3][fit]),
            corr(derivative[selected], slopes[selected]) if count > 40 else 0.0,
        )

    trials = np.array([compare(face * (1 + s * x)) for s in SKEWS])
    joint = trials @ np.array([0.2, 0.8])
    best = joint.argmax()
    scores = {
        "tone": SKEWS[trials[:, 0].argmax()],
        "line": SKEWS[trials[:, 1].argmax()] if count > 40 else 0.0,
        "joint": SKEWS[best],
        "fit": joint[best],
        "gain": joint[best] - joint[len(SKEWS) // 2],
        "side": light[0],
        "samples": count,
    }
    status = "accepted"
    if abs(light[0]) < 0.20 or count < 80 or joint[best] < 0.85:
        status = "weak_light"
    elif (
        scores["gain"] < 0.003
        or scores["tone"] * scores["line"] <= 0
        or abs(scores["tone"] - scores["line"]) > 0.35
    ):
        status = "ambiguous"
    depth = deform(prior, scores["joint"], limit) if status == "accepted" else prior
    return Estimate(depth, lines, scores, status)


def deform(prior, skew, limit=None):
    h, w = prior.shape
    weight = 1 if limit is None else np.clip((limit - np.arange(h)[:, None]) / 32, 0, 1)
    weight = weight**2 * (3 - 2 * weight)
    return np.clip(
        prior + (prior - 0.015) * skew * np.linspace(-1.0, 1.0, w) * weight, 0, 1
    )
