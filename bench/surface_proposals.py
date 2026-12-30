"""Conditional single-image shape hypotheses for the G3/G4 development set."""

import cv2 as cv
import numpy as np
from s2_detect import detect


def perspective(gray):
    """Intersect long oblique segments. Require support on both sides of focus."""
    h, w = gray.shape
    lines = cv.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    # OpenCV 4 returns (N, 1, 4) and OpenCV 5 returns (N, 4).
    a, b = np.split(lines.reshape(-1, 4), 2, axis=1)
    delta = b - a
    length = np.linalg.norm(delta, axis=1)
    keep = (length > w * 0.075) & (abs(delta).min(1) > 0.15 * length)
    if keep.sum() < 8:
        return None
    normal = delta[keep, ::-1] * [1, -1] / length[keep, None]
    rhs = (normal * a[keep]).sum(1)
    p, q = np.triu_indices(len(rhs), 1)
    mat = np.stack([normal[p], normal[q]], axis=1)
    good = abs(np.linalg.det(mat)) > 0.4
    if not good.any():
        return None
    points = np.linalg.solve(
        mat[good], np.stack([rhs[p], rhs[q]], axis=1)[good, :, None]
    )[..., 0]
    points = points[((points / [w, h] > 0.1) & (points / [w, h] < 0.9)).all(1)]
    if not len(points):
        return None
    error = abs(points @ normal.T - rhs)
    weight = length[keep]
    inliers = error < w * 0.012
    best = inliers[np.argmax(inliers @ weight)]
    if best.sum() < 8 or weight[best].sum() < 1.2 * w:
        return None
    vx, vy = np.linalg.lstsq(normal[best], rhs[best], rcond=None)[0]
    xs = a[keep][best, 0]
    if min((xs < vx).sum(), (xs > vx).sum()) < 3:
        return None
    return float(vx), float(vy)


def rounds(gray):
    """Verify circle proposals by angular coverage of radial gradients."""
    g = cv.GaussianBlur(gray, (5, 5), 1.4)
    circles = cv.HoughCircles(
        g,
        cv.HOUGH_GRADIENT_ALT,
        1.5,
        26,
        param1=130,
        param2=0.60,
        minRadius=17,
        maxRadius=50,
    )
    if circles is None:
        return []
    kept = []
    for x, y, r in circles[0]:
        if all(np.hypot(x - a, y - b) > 0.75 * (r + c) for a, b, c in kept):
            kept.append((x, y, r))
    # A lone round contour provides too little support for repeating objects.
    return kept if len(kept) >= 3 else []


def propose(node, rgb, scene):
    ids, arcs, box, _ = detect(node, rgb)
    y, x = np.indices(scene.shape, dtype="f")
    h, w = scene.shape
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    if box is not None:
        return 1 - box[3], "planes", box[0]
    vp = perspective(gray)
    if vp is not None:
        a, b = vp
        # Approximate inverse depth in a rectangular tunnel of unknown proportions.
        return (
            np.maximum(abs(x - a) / (w * 0.55), abs(y - b) / (h * 0.72)).clip(0, 1),
            "focus",
            vp,
        )
    base = scene.copy()
    if arcs:
        border = np.bincount(ids[0]).argmax()
        base[ids == border] = 0.1
        for i, a, b, r in arcs:
            mask = ids == i
            base[mask] = 0.53 + 0.24 * np.sqrt(
                np.maximum(0, 1 - ((x[mask] - a) ** 2 + (y[mask] - b) ** 2) / r**2)
            )
        return base, "arcs", len(arcs)
    circles = rounds(gray)
    for a, b, r in circles:
        cap = np.maximum(0, 1 - ((x - a) ** 2 + (y - b) ** 2) / r**2)
        base += 0.19 * cap
    return base, "rounds" if circles else "scene", len(circles)
