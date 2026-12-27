"""RGB-only proposals. No renderer, label files or depth inputs."""

import numpy as np


def partition(node, rgb):
    """Use Relief's connected regions on linear chromaticity."""
    h, w, _ = rgb.shape
    x = rgb.astype(np.float32) / 255
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    chroma = np.ascontiguousarray(x / x.sum(axis=2, keepdims=True).clip(0.01))
    ids = np.empty((h, w), np.uint32)
    z = np.empty((h, w), np.float32)
    stats = np.empty(3, np.uintp)
    result = node._scene(w, h, chroma, 400, 0, ids, z, np.empty_like(z), stats)
    if result != b"ok":
        raise RuntimeError(result)
    # Adjacent fragments of a shaded material can have different region IDs.
    # Pool the largest region colors, then assign pixels to the nearest mode.
    centers = []
    for i in np.bincount(ids.ravel()).argsort()[::-1][:24]:
        samples = chroma[ids == i]
        if len(samples) < 0.001 * h * w:
            break
        c = np.median(samples, axis=0)
        if all(np.linalg.norm(c - p) > 0.04 for p in centers):
            centers.append(c)
    if not centers:
        return np.zeros_like(ids)
    best = np.full((h, w), np.inf)
    for i, c in enumerate(centers):
        cost = ((chroma - c) ** 2).sum(axis=2)
        update = cost < best
        ids[update] = i
        best[update] = cost[update]
    return ids


def split_materials(node, labels):
    """Separate disconnected objects with the same color but keep backdrop holes."""
    h, w = labels.shape
    bg = np.bincount(
        np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    ).argmax()
    # At scale 1, constant codes merge only across like-colored neighbors
    # until the scene segmenter's small-component cleanup.
    codes = np.repeat((labels.astype(np.float32) / 24)[:, :, None], 3, axis=2)
    components = np.empty_like(labels)
    z = np.empty_like(labels, dtype=np.float32)
    stats = np.empty(3, np.uintp)
    result = node._scene(w, h, codes, 1, 0, components, z, np.empty_like(z), stats)
    if result != b"ok":
        raise RuntimeError(result)
    out = labels.copy()
    next_id = int(labels.max()) + 1
    for i in np.unique(labels):
        if i == bg:
            continue
        mask = labels == i
        counts = np.bincount(components[mask])
        for j in np.flatnonzero(counts >= 0.004 * h * w):
            if j != counts.argmax():
                out[mask & (components == j)] = next_id
                next_id += 1
    return out


def circle(points):
    center = points.mean(axis=0)
    p = points - center
    design = np.column_stack((2 * p, np.ones(len(p))))
    coef, _, rank, _ = np.linalg.lstsq(design, (p * p).sum(axis=1), rcond=None)
    if rank < 3:
        return None
    xy = center + coef[:2]
    r = np.sqrt(coef[2] + coef[:2] @ coef[:2])
    return *xy, r


def robust_circle(points):
    """Sample triples, then refit the largest consensus of subpixel edges."""
    rng = np.random.default_rng(43)
    p, q, t = points[rng.integers(len(points), size=(3, 256))]
    a, b = q - p, t - p
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    valid = abs(det) > 1
    if not valid.any():
        return None
    a, b = a[valid], b[valid]
    u, v = (a * a).sum(axis=1) / 2, (b * b).sum(axis=1) / 2
    shift = (
        np.column_stack((u * b[:, 1] - v * a[:, 1], v * a[:, 0] - u * b[:, 0]))
        / det[valid, None]
    )
    centers = p[valid] + shift
    radii = np.linalg.norm(shift, axis=1)
    sample = points[:: max(1, len(points) // 512)]
    error = abs(np.linalg.norm(sample - centers[:, None], axis=2) - radii[:, None])
    k = (error < 1.5).sum(axis=1).argmax()
    cx, cy = centers[k]
    r = radii[k]
    for _ in range(3):
        keep = abs(np.hypot(points[:, 0] - cx, points[:, 1] - cy) - r) < 1.6
        if keep.mean() < 0.55:
            return None
        fit = circle(points[keep])
        if fit is None:
            return None
        cx, cy, r = fit
    return cx, cy, r


def majority(labels):
    """Suppress isolated chromaticity assignments using a 5x5 plurality."""
    p = np.pad(labels, 2, mode="edge")
    votes = np.zeros_like(labels)
    result = labels.copy()
    for label in np.unique(labels):
        a = np.pad((p == label).astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        count = a[5:, 5:] - a[5:, :-5] - a[:-5, 5:] + a[:-5, :-5]
        update = count > votes
        votes[update] = count[update]
        result[update] = label
    return result


def arcs(labels, gap=3):
    """Find compact patches bounded by a circular arc against the border material."""
    h, w = labels.shape
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    bg = np.bincount(border).argmax()
    if (border == bg).mean() < 0.65:
        return []
    found = []
    for i in np.unique(labels):
        if i == bg:
            continue
        y, x = np.where(labels == i)
        if len(x) < 0.004 * h * w:
            continue
        near = labels == i
        for _ in range(gap):
            p = np.pad(near, 1)
            near = (
                p[1:-1, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[:-2, 1:-1] | p[2:, 1:-1]
            )
        samples = []
        for axis in (0, 1):
            a, b = (
                (labels[:-1], labels[1:])
                if axis == 0
                else (labels[:, :-1], labels[:, 1:])
            )
            na, nb = (near[:-1], near[1:]) if axis == 0 else (near[:, :-1], near[:, 1:])
            v, u = np.where(((a == bg) & (b != bg) & nb) | ((b == bg) & (a != bg) & na))
            samples.append(
                np.column_stack((u + 0.5 * (axis == 1), v + 0.5 * (axis == 0)))
            )
        points = np.vstack(samples)
        if len(points) < 0.09 * min(h, w):
            continue
        fit = robust_circle(points) if gap else circle(points)
        if fit is None:
            continue
        cx, cy, r = fit
        if not 0.04 * min(h, w) < r < 0.42 * min(h, w):
            continue
        err = abs(np.hypot(points[:, 0] - cx, points[:, 1] - cy) - r)
        radial = np.hypot(x - cx, y - cy)
        if (
            np.quantile(err, 0.6 if gap else 0.9) > max(1.5, 0.035 * r)
            or (radial <= r + 2).mean() < 0.94
        ):
            continue
        if len(x) < 0.22 * np.pi * r * r:
            continue
        found.append((int(i), float(cx), float(cy), float(r)))
    return found


def box(labels):
    """Recognize four border surfaces and an optional narrow interior panel."""
    h, w = labels.shape

    def mode(x):
        return np.bincount(x).argmax()

    left, right, top, bottom = [
        mode(a) for a in (labels[:, 0], labels[:, -1], labels[0], labels[-1])
    ]
    if (
        len({left, right, top, bottom}) < 3
        or {left, right} & {top, bottom}
        or top == bottom
    ):
        return None
    walls = (labels == left) | (labels == right)
    # Find tall columns of wall evidence and the central gap between them.
    cols = np.flatnonzero(walls.sum(axis=0) > 0.09 * h)
    if len(cols) < 2:
        return None
    k = np.diff(cols).argmax()
    lo, hi = cols[k], cols[k + 1]
    if hi - lo < 0.1 * w or lo < 0.1 * w or hi > 0.9 * w:
        return None
    y, x = np.indices(labels.shape)
    ids = np.zeros_like(labels)
    ids[walls & (x <= lo)] = 1
    ids[walls & (x >= hi)] = 2
    ids[labels == top] = 3
    ids[labels == bottom] = 4
    # A narrow, tall interior material may occlude a wall or two contacts.
    for label in set(np.unique(labels)) - {left, right, top, bottom}:
        v, u = np.where(labels == label)
        if len(u) < 0.005 * h * w:
            continue
        x0, x1 = np.quantile(u, [0.01, 0.99])
        y0, y1 = np.quantile(v, [0.01, 0.99])
        if y1 - y0 > 0.35 * h and y1 - y0 > 3 * (x1 - x0):
            ids[labels == label] = 5
    # Fit the four wall boundaries from the outermost supported pixel in
    # each column. Exclude missing columns instead of bridging occluders.
    equations = []
    for wall in (1, 2):
        mask = ids == wall
        u = np.flatnonzero(mask.sum(axis=0) > 0.09 * h)
        if len(u) < 0.12 * w:
            return None
        for v in (mask.argmax(axis=0) - 0.5, h - 0.5 - mask[::-1].argmax(axis=0)):
            design = np.column_stack((u, np.ones_like(u)))
            keep = np.ones(len(u), bool)
            for _ in range(3):
                slope, offset = np.linalg.lstsq(design[keep], v[u][keep], rcond=None)[0]
                keep = abs(v[u] - design @ [slope, offset]) < 2
                if keep.mean() < 0.60:
                    return None
            if not 0.12 < abs(slope) < 3:
                return None
            equations.append([-slope, 1, offset])
    eq = np.array(equations)
    vp, _, rank, _ = np.linalg.lstsq(eq[:, :2], eq[:, 2], rcond=None)
    vx, vy = vp
    if rank < 2 or not lo < vx < hi or np.max(abs(eq[:, :2] @ vp - eq[:, 2])) > 3:
        return None
    # Intersect the fitted contacts with both rear wall boundaries.
    a, b = lo + 0.5, hi - 0.5
    ends = eq[:, 2] - eq[:, 0] * [a, a, b, b]
    c, d = np.mean(ends.reshape(2, 2), axis=0)
    if not 0 < c < vy < d < h:
        return None
    # Each ray hits the plane with the largest inverse depth first.
    inv = np.stack(
        [
            np.ones_like(x),
            (x - vx) / (a - vx),
            (x - vx) / (b - vx),
            (y - vy) / (c - vy),
            (y - vy) / (d - vy),
        ]
    )
    surfaces = inv.argmax(axis=0)
    ratio = 1 / inv.max(axis=0)
    post = ids == 5
    if post.any():
        foot = np.where(post)[0].max() + 0.5
        if foot > d:
            surfaces[post] = 5
            ratio[post] = (d - vy) / (foot - vy)
    return vp, np.array([a, b, c, d]), surfaces, ratio


def detect(node, rgb):
    """Run both hypotheses unconditionally, without a scene selector."""
    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
        or min(rgb.shape[:2]) < 24
    ):
        raise ValueError("Expected an RGB byte image at least 24 pixels per side")
    labels = partition(node, rgb)
    direct = arcs(labels, gap=0)
    clean = split_materials(node, majority(labels))
    candidates = {c[0]: c for c in arcs(clean)}
    candidates.update({c[0]: c for c in direct})
    return clean, list(candidates.values()), box(labels), direct
