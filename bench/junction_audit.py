"""Replay the Zig scene contour gates on native label maps and track locations."""

import numpy as np


def trace(labels, x, y, r, tol):
    q = labels[y - r : y + r, x - r : x + r]
    ring = np.concatenate((q[0, :-1], q[:-1, -1], q[-1, :0:-1], q[:0:-1, 0]))
    starts = np.flatnonzero(ring != np.roll(ring, 1))
    if len(starts) != 3:
        return "runs"
    lengths = np.diff(np.r_[starts, starts[0] + len(ring)])
    for k in np.argsort(abs(lengths - (4 * r - 2)), kind="stable"):
        if abs(lengths[k] - (4 * r - 2)) <= tol and min(np.delete(lengths, k)) >= r:
            return tuple(np.roll(ring[starts], -k))
    return "angles"


def audit(ids, r, tol=1):
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    y, x = np.where((a != b).astype(int) + (a != c) + (b != d) + (c != d) == 3)
    h, w = ids.shape
    log = {}
    for i, j in zip(x + 1, y + 1, strict=True):
        if min(i, j, w - i, h - j) < 2 * r:
            continue
        inner = trace(ids, i, j, r, tol)
        if isinstance(inner, str):
            reason = "inner_" + inner
        else:
            outer = trace(ids, i, j, 2 * r, tol)
            if isinstance(outer, str):
                reason = "outer_" + outer
            else:
                reason = "pass" if inner == outer else "order"
        log[i, j] = reason
    return log


def stage(node, frame, side):
    h, w = frame.shape[:2]
    scale = min(1, side / max(h, w))
    h, w = round(h * scale), round(w * scale)
    rgb = node._resized_rgb(frame, "sRGB", h, w)
    ids = np.empty((h, w), "uint32")
    z, prior = np.empty((2, h, w), "f")
    stats = np.empty(3, np.uintp)
    status = node._scene(w, h, rgb, 400, 0.65, ids, z, prior, stats)
    if status != b"ok":
        raise RuntimeError(status)
    r = max(3, min(h, w) // 100)
    log = audit(ids, r)
    if list(log.values()).count("pass") != stats[1]:
        raise AssertionError("Contour replay disagrees with native detector")
    return ids, 1 - z, prior - z, log


def track(low, high):
    """Best stage reached within six high-resolution pixels of a doubled vertex."""
    ranks = [
        "pass",
        "order",
        "outer_angles",
        "outer_runs",
        "inner_angles",
        "inner_runs",
    ]
    for (x, y), state in low.items():
        if state != "pass":
            continue
        matches = [
            (ranks.index(s), (i - 2 * x) ** 2 + (j - 2 * y) ** 2, i, j)
            for (i, j), s in high.items()
            if (i - 2 * x) ** 2 + (j - 2 * y) ** 2 <= 36
        ]
        if matches:
            k, _, i, j = min(matches)
            yield x, y, i, j, ranks[k]
        else:
            yield x, y, None, None, "no_vertex"
