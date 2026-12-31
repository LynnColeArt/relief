"""G62–65. Local valley-to-crest coordinates and orthogonal companions."""

import cv2 as cv
import numpy as np
from basin_graph import standard
from basin_light import integrate, orientation
from basin_transfer import illumination
from diffusion_score import smooth
from dual_traces import crests, drainage
from scipy.ndimage import label
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree


def edges(shape):
    i = np.arange(np.prod(shape)).reshape(shape)
    return np.r_[i[:, :-1].ravel(), i[:-1].ravel()], np.r_[
        i[:, 1:].ravel(), i[1:].ravel()
    ]


def matrix(n, a, b, w):
    W = csr_matrix((w, (a, b)), shape=(n, n))
    W = W + W.T
    return diags(np.asarray(W.sum(1)).ravel()) - W


def harmonic(r, d, ratio=1):
    """Solve the discrete Dirichlet problem with reflecting frame boundaries."""
    keep = r ^ d
    if not (r & keep).any() or not (d & keep).any():
        return np.full(r.shape, 0.5)
    a, b = edges(r.shape)
    L = matrix(r.size, a, b, np.where(b - a == 1, float(ratio), 1.0))
    free = ~keep.ravel()
    z = (r & keep).astype(float).ravel()
    z[free] = spsolve(L[free][:, free], -(L @ z)[free])
    return z.reshape(r.shape)


def along(u, anchors):
    """Project the rotated gradient into a scalar coordinate within each flank."""
    a, b = edges(u.shape)
    use = ~(anchors.ravel()[a] | anchors.ravel()[b])
    a, b = a[use], b[use]
    dy, dx = np.gradient(u)
    g = (
        np.where(
            b - a == 1, -(dy.ravel()[a] + dy.ravel()[b]), dx.ravel()[a] + dx.ravel()[b]
        )
        * 0.5
    )
    rhs = np.bincount(b, g, u.size) - np.bincount(a, g, u.size)
    L = matrix(u.size, a, b, np.ones(len(a)))
    v = spsolve(L + diags(np.full(u.size, 1e-5)), rhs).reshape(u.shape)
    vy, vx = np.gradient(v)
    det = dx * vy - dy * vx
    interior = cv.dilate(anchors.astype("uint8"), np.ones((3, 3), np.uint8)) == 0
    return v, interior & (det > 1e-7), interior


def bridge(r, d, limit=24, curved=False):
    """Mutual tangent continuation. Forbid bridges through other traces."""
    count = cv.filter2D(
        r.astype("uint8"), -1, np.ones((3, 3)), borderType=cv.BORDER_CONSTANT
    )
    ends = np.argwhere(r & (count == 2))
    if len(ends) < 2:
        return r.copy()
    labels, _ = label(r, np.ones((3, 3)))
    tangent = []
    for y, x in ends:
        lo = np.maximum([y - 6, x - 6], 0)
        crop = np.s_[lo[0] : y + 7, lo[1] : x + 7]
        component, _ = label(r[crop], np.ones((3, 3)))
        p = np.argwhere(component == component[y - lo[0], x - lo[1]]) + lo
        t = np.array([y, x]) - p.mean(0)
        tangent.append(t / max(1e-8, np.linalg.norm(t)))
    best = {}
    for i, j in sorted(cKDTree(ends).query_pairs(limit)):
        p, q = ends[[i, j]]
        if labels[tuple(p)] == labels[tuple(q)]:
            continue
        length = np.linalg.norm(q - p)
        direction = (q - p) / length
        align = min(tangent[i] @ direction, -tangent[j] @ direction)
        if align < (0.5 if curved else 0.78):
            continue
        cost = length + 18 * (1 - align)
        for s, t in ((i, j), (j, i)):
            if s not in best or cost < best[s][0]:
                best[s] = (cost, t)
    result = r.copy()
    for i, (_, j) in best.items():
        if j < i or best[j][1] != i:
            continue
        p, q = ends[[i, j]]
        length = np.linalg.norm(q - p)
        if curved:
            t = np.linspace(0, 1, int(3 * length) + 1)[:, None]
            curve = (
                p
                + (q - p) * t * t * (3 - 2 * t)
                + length * t * (1 - t) * ((1 - t) * tangent[i] + t * tangent[j])
            )
            line = np.rint(curve).astype(int)
            y, x = line[np.r_[True, np.any(np.diff(line, axis=0), axis=1)]].T
            if (
                min(y.min(), x.min()) < 0
                or y.max() >= r.shape[0]
                or x.max() >= r.shape[1]
            ):
                continue
        else:
            y, x = np.rint(np.linspace(p, q, int(np.ceil(length)) + 1)).astype(int).T
        if d[y, x].any() or result[y[1:-1], x[1:-1]].any():
            continue
        result[y, x] = True
    return result


def select(r, d):
    """Test alternative flow metrics on withheld anchor blocks before refitting."""
    y, x = np.indices(r.shape)
    hold = (x // 13 + 3 * (y // 13)) % 5 == 0
    rr = r & ~hold
    dd = d & ~hold
    ratios = (1.0, 0.25, 4.0)
    costs = []
    for ratio in ratios:
        test = harmonic(bridge(rr, dd), dd, ratio)
        errors = [
            np.mean((test[hold & m] - v) ** 2)
            for m, v in ((r, 1), (d, 0))
            if (hold & m).any()
        ]
        costs.append(np.mean(errors) if errors else 0.0)
    return ratios[np.argmin(costs)], costs


def natural(node, rgb):
    import torch

    h, w = rgb.shape[:2]
    linear = node._resized_rgb(torch.from_numpy(rgb.copy()), "sRGB", h, w)
    height, conf = np.empty((2, h, w), np.float32)
    status = node._natural(
        w, h, linear, 1, 0, 0.65, 16, height, conf, np.empty(3, np.float32)
    )
    if status != b"ok":
        raise RuntimeError(status)
    return height.astype(float)


def recover(rgb, valid=None):
    signal = illumination(rgb)
    base = integrate(signal, orientation(signal, None))
    r = crests(signal)[0]
    d = drainage(rgb.mean(2))[0]
    if valid is not None:
        r &= valid
        d &= valid
    ratio, cost = select(r, d)
    repaired = bridge(r, d)
    if valid is not None:
        repaired &= valid
    u = harmonic(repaired, d, ratio)
    v, good, interior = along(u, repaired | d)
    # Require positive local orientation before contributing coordinate relief.
    support = smooth(good.astype(float), 3)
    shape = smooth((u * u * (3 - 2 * u) - 0.5) * support, 3)
    return (
        base,
        r,
        d,
        repaired,
        u,
        v,
        good,
        interior,
        ratio,
        cost,
        base + 0.4 * standard(shape),
    )


def fine(a):
    return a - smooth(a, 2.5)
