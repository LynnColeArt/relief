"""Fixed-size material atlas. The sampler has no write access to trusted detail."""

import cv2 as cv
import numpy as np
from transport_lab import X, geometry, remap
from transport_protect import protect

# Two disjoint material charts in one texture, with padding between surfaces.
H, W = 560, 337
V, U = np.indices((H, W), dtype="f")


def scene(t):
    """Orthographic ruled strips. Each row integrates unit-length tangents."""
    p = 2 * np.pi * t / 10
    phase = 2 * np.pi * t / 25
    fold = (1 - np.cos(p)) / 2
    v, u = np.indices((333, 337), dtype="f")
    a = fold * (
        2.32 * np.sin((u - 168) / 38 + 0.68 * np.sin((v - 166) / 65 + phase))
        + 0.4 * (v - 166) / 166
        + 0.22 * np.sin(u / 9 + phase)
    )
    x = np.cumsum(np.cos(a), axis=1)
    z = np.cumsum(np.sin(a), axis=1)
    x = x - x[:, 168:169] + 188 + 45 * fold + 18 * np.sin(phase)
    z = z - z[:, 168:169]
    # A projected unit segment spans at most one integer column.
    dx = np.diff(x, axis=1)
    start = x[:, :-1]
    col = np.where(dx > 0, np.ceil(start), np.floor(start)).astype("i")
    frac = (col - start) / np.where(abs(dx) > 1e-7, dx, 1)
    eligible = (abs(dx) > 1e-7) & (frac >= 0) & (frac < 1) & (col >= 0) & (col < 448)
    r, c = np.where(eligible)
    f = frac[r, c]
    distance = z[r, c] + f * (z[r, c + 1] - z[r, c])
    row = r + 60 + round(21 * np.sin(phase))
    idx = row * 448 + col[r, c]
    order = np.argsort(-distance)
    _, winners, counts = np.unique(idx[order], return_index=True, return_counts=True)
    win = order[winners]
    ij = (row[win], col[r[win], c[win]])
    owner = np.zeros(X.shape, "uint8")
    depth = np.full_like(X, 0.08)
    uv = np.zeros((*X.shape, 2), "f")
    light = np.ones_like(X)
    owner[ij] = 1
    uv[ij] = np.column_stack([c[win] + f[win], r[win]])
    depth[ij] = 0.45 + distance[win] / 680
    slope = a[r[win], c[win]]
    light[ij] = 0.78 + 0.22 * np.cos(slope + 0.85 * np.sin(phase))
    # The stone moves independently and crosses the face once per cycle.
    sx = 339 - 164 * fold + 23 * np.sin(phase)
    sy = 394 - 235 * fold
    angle = 46 * np.sin(p + 0.65 * phase)
    rock, d, _, coords, *_ = geometry((188, 226, 0, sx, sy, angle))
    front = rock == 2
    owner[front] = 2
    depth[front] = d[front]
    uv[front] = (coords[front] - [337, 449]) * 1.45 + [132, 450]
    light[front] = 0.93 + 0.07 * np.cos(phase)
    return owner, depth, uv, light, int((counts > 1).sum())


def reference(initial):
    """Bootstrap exclusively from visible pixels of the first photograph."""
    owner = scene(0)[0]
    chart = np.where(V <= 332, 1, 2)
    xy = np.dstack(
        [
            np.where(chart == 1, U + 20, U - 132 + 339),
            np.where(chart == 1, V + 60, V - 450 + 394),
        ]
    ).astype("f")
    known = (
        (remap(owner, xy) == chart)
        & (xy[..., 0] < 448)
        & (xy[..., 1] < 512)
        & ((V <= 332) | (V >= 335))
    )
    return remap(initial, xy) * known[..., None], known


def stamp(cx, cy):
    return (abs(U - cx) + abs(V - cy) < 23) & (abs(U - cx) + abs(V - cy) > 10)


MARKS = {
    "paint": stamp(241, 157),
    "ghost": stamp(241, 231),
    "stone": (abs(U - 121) < 30) & (abs(V - 478) < 5),
}
INK = np.array([0.08, 0.08, 0.96], dtype="f")  # BGR
EVENTS = {
    8: ("paint", True),
    18: ("stone", True),
    32: ("paint", False),
    40: ("paint", True),
}
ACCIDENTS = (9, 10, 11, 19, 20, 21, 29, 30, 31, 40)


class Atlas:
    def __init__(self, initial):
        self.original, self.known = reference(initial)
        self.trusted = self.original.copy()
        self.dynamic = self.original.copy()
        self.edited = np.zeros_like(self.known)
        self.seen = self.known.copy()

    @property
    def nbytes(self):
        return sum(a.nbytes for a in vars(self).values())

    def edit(self, mask, color):
        """Explicit material-space paint or restore. Reset stale context locally."""
        self.trusted[mask] = self.original[mask] if color is None else color
        self.dynamic[mask] = self.trusted[mask]
        self.edited[mask] = color is not None

    def update(self, image, owner, uv, light):
        # A generated sample updates context only. Reject ambiguous contour taps.
        safe = np.zeros_like(owner, bool)
        for j in (1, 2):
            safe |= cv.erode((owner == j).astype("uint8"), np.ones((3, 3), "uint8")) > 0
        i, j = np.rint(uv[safe]).astype("i").T
        self.dynamic[j, i] = np.clip(image[safe] / light[safe, None], 0, 1)
        self.seen[j, i] = True

    def prepare(self, owner, depth, uv, light, overlap):
        reliable = self.known | self.edited
        filled = remap(self.seen.astype("f"), uv) > 0.99
        reliable_view = remap(reliable.astype("f"), uv) > 0.99
        rgb = remap(self.dynamic, uv)
        anchor = remap(self.trusted, uv)
        for layer in (1, 2):
            valid = (owner == layer) & reliable_view
            weight = valid.astype("f")
            delta = cv.GaussianBlur((rgb - anchor) * weight[..., None], (0, 0), 8)
            denom = cv.GaussianBlur(weight, (0, 0), 8)
            rgb[valid] = anchor[valid] + 0.35 * delta[valid] / np.maximum(
                0.01, denom[valid, None]
            )
            rgb[(owner == layer) & ~filled] = (
                anchor[valid].mean(0) if valid.any() else 0.35
            )
        rgb *= light[..., None]
        rgb[owner == 0] = 0.35
        rgb = np.clip(rgb, 0, 1)
        return rgb, protect(rgb, owner, reliable_view)
