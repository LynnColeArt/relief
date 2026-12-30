"""Plan a translation from one reference patch. No observations enter ranking."""

import cv2 as cv
import numpy as np


def directions():
    # Camera motion in image coordinates. Nearer points move oppositely.
    angle = np.arange(8) * np.pi / 4
    return np.round(np.column_stack((np.cos(angle), np.sin(angle))), 12)


def register(ref, obs):
    """Estimate reference-to-camera similarity from background consensus."""
    a, b = [cv.cvtColor(im, cv.COLOR_RGB2GRAY) for im in (ref, obs)]
    p = cv.goodFeaturesToTrack(a, 1000, 0.004, 6)
    if p is None or len(p) < 16:
        return None
    options = {"winSize": (17, 17), "maxLevel": 2}
    q, ok, _ = cv.calcOpticalFlowPyrLK(a, b, p, None, **options)
    back, valid, _ = cv.calcOpticalFlowPyrLK(b, a, q, None, **options)
    keep = (ok & valid).ravel().astype(bool) & (
        np.linalg.norm((back - p)[:, 0], axis=1) < 0.7
    )
    if keep.sum() < 16:
        return None
    mat, inliers = cv.estimateAffinePartial2D(
        p[keep], q[keep], ransacReprojThreshold=0.85
    )
    if mat is None or inliers.mean() < 0.65:
        return None
    samples = p[keep][inliers.ravel() > 0, 0]
    if len(samples) < 16 or np.any(
        np.ptp(samples, axis=0) < 0.45 * np.array(a.shape[::-1])
    ):
        return None
    return mat


def align(obs, mat):
    return cv.warpAffine(
        obs, mat, obs.shape[1::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )


def templates(ref, center, actions, depths):
    """For each direction and positive offset, compare two texture predictions
    at the same destination. The inner patch must remain visible."""
    ref = ref.astype("f")
    x, y = center
    model = []
    for action in actions:
        candidates = []
        for d in depths:
            delta = -action * d
            j, i = np.rint(delta).astype(int)
            u, v = x + j, y + i
            if min(u, v, ref.shape[1] - u - 1, ref.shape[0] - v - 1) < 4:
                raise ValueError("Patch outside search area")
            flat = ref[v - 3 : v + 4, u - 3 : u + 4]
            moved = cv.getRectSubPix(ref, (7, 7), (u - delta[0], v - delta[1]))
            candidates.append((u, v, flat, moved))
        model.append(candidates)
    return model


def sensitivity(model):
    return np.array([[np.mean((f - m) ** 2) for _, _, f, m in row] for row in model])


def choose(energy):
    # Maximize the weakest test against the stationary hypothesis.
    return int(np.argmax(energy.min(axis=1)))


def observe(row, image):
    """Return stationary cost, moving cost and separation for each hypothesis."""
    values = []
    for u, v, f, m in row:
        patch = image[v - 3 : v + 4, u - 3 : u + 4].astype("f")
        values.append(
            [
                np.mean((patch - f) ** 2),
                np.mean((patch - m) ** 2),
                np.mean((m - f) ** 2),
            ]
        )
    return np.array(values)


def decide(observations, *, baseline=True):
    """Only claim flatness relative to tested offsets and verified camera travel."""
    if not baseline or not observations or any(v is None for v in observations):
        return "unknown", None
    a = np.array(observations)
    flat, moved, signal = a.transpose(2, 0, 1)
    visible = signal >= 10**2
    gain = flat - moved
    support = visible & (moved <= 14**2) & (gain > 0.5 * signal)
    veto = visible & (gain < -0.5 * signal)
    strong = support.any(0) & ~veto.any(0)
    if strong.any():
        return "raised", int(np.argmax(np.where(strong, -moved.sum(0), -np.inf)))
    if visible.any(0).all() and np.all(flat <= 14**2) and np.all(veto.any(0)):
        return "flat", None
    return "unknown", None


def retry(power, first, initial):
    """Cover as many still-plausible offsets as possible, then maximize contrast."""
    remain = np.ones(power.shape[1], bool)
    if initial is not None:
        flat, moved, signal = initial.T
        remain = ~((signal >= 100) & (moved - flat > 0.5 * signal))
    if not remain.any():
        return None
    choices = power[:, remain].copy()
    choices[first] = -1
    best = max(
        range(len(choices)), key=lambda i: ((choices[i] >= 100).sum(), choices[i].min())
    )
    return best if choices[best].max() >= 100 else None
