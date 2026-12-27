"""Single-channel shape probes. All input frames are 8-bit monochrome."""

import cv2 as cv
import numpy as np


def circles(im):
    h, w = im.shape
    scale = min(h, w)
    smooth = cv.GaussianBlur(im, (5, 5), 1.3)
    raw = cv.HoughCircles(
        smooth,
        cv.HOUGH_GRADIENT,
        1,
        scale * 0.05,
        param1=65,
        param2=22,
        minRadius=int(scale * 0.065),
        maxRadius=int(scale * 0.25),
    )
    if raw is None:
        return []
    gx = cv.Sobel(smooth, cv.CV_32F, 1, 0)
    gy = cv.Sobel(smooth, cv.CV_32F, 0, 1)
    theta = np.arange(180) * np.pi / 90
    a, b = np.cos(theta), np.sin(theta)
    found = []
    for cx, cy, r in raw.reshape(-1, 3)[:200].astype(float):
        if min(cx, cy, w - cx, h - cy) < 0.85 * r:
            continue
        radius = r + np.arange(-2, 3)[:, None]
        x = np.clip(np.rint(cx + radius * a).astype(int), 0, w - 1)
        y = np.clip(np.rint(cy + radius * b).astype(int), 0, h - 1)
        dx, dy = gx[y, x], gy[y, x]
        radial = dx * a + dy * b
        tangent = dy * a - dx * b
        good = (abs(radial) > 48) & (abs(tangent) < 0.32 * abs(radial))
        support = np.any(good, axis=0)
        # Reject discontinuous votes from printed textures.
        runs = np.convolve(np.tile(support, 2), np.ones(15), mode="valid")
        if (runs[:180] >= 11).sum() < 35:
            continue
        u, v = np.mgrid[-0.40:0.41:0.04, -0.40:0.41:0.04]
        yy, xx = np.rint(cy + r * u).astype(int), np.rint(cx + r * v).astype(int)
        if (
            np.hypot(gx[yy, xx], gy[yy, xx]) > 48
        ).mean() > 0.12 or support.mean() < 0.38:
            continue
        found.append((float(support.mean()), cx, cy, r))
    accepted = []
    for item in sorted(found, reverse=True):
        if all(
            np.hypot(item[1] - c[1], item[2] - c[2]) > 0.55 * max(item[3], c[3])
            for c in accepted
        ):
            accepted.append(item)
    return accepted


def rectangles(im):
    h, w = im.shape
    rear = []
    posts = []
    hist = np.bincount(im.ravel())
    for tone in np.argsort(hist)[::-1][:16]:
        mask = cv.inRange(im, int(tone) - 3, int(tone) + 3)
        # Thin trim may share the panel intensity and connect to it.
        opened = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
        clean = cv.connectedComponentsWithStats(opened, connectivity=4)[2]
        for x, y, a, b, count in clean[1:]:
            if (
                b > 0.35 * h
                and b > 3 * a
                and count > 0.75 * a * b
                and min(x, y, w - x - a, h - y - b) > 3
            ):
                posts.append((count, x, y, a, b))
        _, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=4)
        for i in np.where(stats[:, 4] > 0.015 * w * h)[0]:
            x, y, a, b, count = stats[i]
            if not i or min(x, y, w - x - a, h - y - b) < 3:
                continue

            if not (
                0.6 < a / b < 3
                and count > 0.59 * a * b
                and abs(x + a / 2 - w / 2) < w * 0.19
                and abs(y + b / 2 - h / 2) < h * 0.19
            ):
                continue
            region = labels[y : y + b, x : x + a] == i
            # Ignore thin connected protrusions into adjacent planes.
            u = np.where(region.sum(axis=0) > 0.3 * b)[0] + x
            v = np.where(region.sum(axis=1) > 0.3 * a)[0] + y
            if len(u) and len(v):
                rear.append(
                    (count, u.min() - 0.5, u.max() + 0.5, v.min() - 0.5, v.max() + 0.5)
                )
    if not rear:
        return None
    panel = np.zeros_like(im, bool)
    if posts:
        _, x, y, a, b = max(posts)
        panel[y : y + b, x : x + a] = True
    return np.array(max(rear)[1:]), panel


def room(im):
    guessed = rectangles(im)
    if guessed is None:
        return None
    (a, b, c, d), post = guessed
    h, w = im.shape
    vx, vy = (a + b) / 2, (c + d) / 2
    slope = (d - c) / (b - a)
    if not 0.15 < slope < 2:
        return None
    # Find local horizontal grid crossings nearest each proposed diagonal.
    diff = np.abs(np.diff(im.astype(float), axis=0))
    pts = []
    for side, u in [(-1, np.arange(int(a))), (1, np.arange(int(b) + 1, w))]:
        for vertical in (-1, 1):
            s = side * vertical
            pred = vy + s * slope * (u - vx)
            v = np.floor(pred).astype(int)
            off = np.arange(-6, 7)[:, None]
            yy = np.clip(v + off, 0, h - 2)
            val = diff[yy, u]
            ok = (val > 4) & (~post[yy, u]) & (~post[yy + 1, u])
            # Downweight weak JPEG ripples without preferring distant trim.
            k = np.argmax(np.minimum(val, 24) - 2 * abs(off), axis=0)
            keep = ok[k, np.arange(len(u))] & (pred > 6) & (pred < h - 7)
            if keep.sum() < w * 0.06:
                return None
            pts.append((u[keep], (v + k - 6 + 0.5)[keep], s))
    # Fit all four rays in a common coordinate system. Unknowns are
    # vertical intercept, slope and slope times horizontal center.
    design = np.vstack(
        [
            np.column_stack([np.ones(len(u)), s * u, -s * np.ones(len(u))])
            for u, v, s in pts
        ]
    )
    obs = np.concatenate([v for u, v, s in pts])
    model = np.array([vy, slope, slope * vx])
    for _ in range(8):
        weight = 1 / np.hypot(0.45, design @ model - obs)
        model = np.linalg.lstsq(design * weight[:, None], obs * weight, rcond=None)[0]
    y, m, t = model
    if m <= 0 or np.median(abs(design @ model - obs)) > 1.25:
        return None
    x = t / m
    if abs(x - vx) + abs(y - vy) > 8:
        return None
    # Orthogonal projection of measured rear extents onto the shared slope.
    r = ((b - a) + m * (d - c)) / (2 * (1 + m * m))
    # A textured object can supply accidental edges along every ray.
    # Require consistent signed contrast across each visible seam.
    for u, _, sign in pts:
        v = np.clip(np.rint(y + sign * m * (u - x)).astype(int), 3, h - 4)
        delta = im[v + 2, u].astype(float) - im[v - 2, u]
        if max((delta > 5).mean(), (delta < -5).mean()) < 0.6:
            return None
    independent = []
    for u, v, sign in pts:
        line = np.column_stack((u, np.ones_like(u)))
        q = np.array([sign * slope, vy - sign * slope * vx])
        for _ in range(8):
            wt = 1 / np.hypot(0.45, line @ q - v)
            q = np.linalg.lstsq(line * wt[:, None], v * wt, rcond=None)[0]
        independent.append([-q[0], 1, q[1]])
    eq = np.asarray(independent)
    ix, iy = np.linalg.lstsq(eq[:, :2], eq[:, 2], rcond=None)[0]
    if not a < ix < b or not c < iy < d:
        return None
    return (
        post,
        (vx, vy, (b - a) / 2, (d - c) / 2),
        (ix, iy, (b - a) / 2, (d - c) / 2),
        (x, y, r, r * m),
    )


def project(shape, post, params):
    x, y, r, s = params
    v, u = np.indices(shape)
    inv = np.stack(
        [np.ones_like(u), (x - u) / r, (u - x) / r, (y - v) / s, (v - y) / s]
    )
    ids = inv.argmax(axis=0)
    depth = 1 / inv.max(axis=0)
    if post.any():
        foot = np.where(post)[0].max() + 0.5
        if foot > y + s:
            ids[post] = 5
            depth[post] = s / (foot - y)
    return ids, depth
