"""Fit competing reflectance predictions on disjoint interior tiles."""

import cv2 as cv
import numpy as np


def lights():
    # Search one half-circle. Reversing the cap reverses both transverse
    # light components exactly, including the attached-shadow terminator.
    az, tilt = np.meshgrid(np.arange(-172.5, 0, 15), [15, 30, 45, 60, 75])
    phi, t = np.radians(az.ravel()), np.radians(tilt.ravel())
    return np.column_stack(
        (np.cos(phi) * np.sin(t), np.sin(phi) * np.sin(t), np.cos(t))
    )


def samples(im, cx, cy, r):
    # The outline is detected separately. No silhouette samples enter the fit.
    y, x = np.indices(im.shape)
    inside = (x - cx) ** 2 + (y - cy) ** 2 < (0.70 * r) ** 2
    y, x = y[inside], x[inside]
    hold = (x // 6 + y // 6) % 2 == 0
    u, v = (x - cx) / r, (y - cy) / r
    w = np.sqrt(1 - u * u - v * v)
    gray = im[y, x].astype(float) / 255
    target = np.where(gray <= 0.04045, gray / 12.92, ((gray + 0.055) / 1.055) ** 2.4)
    return np.column_stack((u, v, w)), target, hold


def score_shape(normals, target, hold, light):
    train = ~hold
    # Flat permits an affine paint or illumination gradient. This includes
    # a constant and competes against varying light over a spherical surface.
    X = normals.copy()
    X[:, 2] = 1
    plane = X @ np.linalg.lstsq(X[train], target[train], rcond=None)[0]

    def error(prediction):
        return float(np.sqrt(np.mean((prediction[hold] - target[hold]) ** 2)))

    def curved(sign):
        L = light.copy()
        L[:, :2] *= sign
        diffuse = np.maximum(0, normals @ L.T)
        a = diffuse[train]
        y = target[train]
        centered = a - a.mean(axis=0)
        gain = np.maximum(
            0,
            ((y - y.mean()) @ centered) / np.maximum(1e-10, (centered**2).sum(axis=0)),
        )
        offset = y.mean() - gain * a.mean(axis=0)
        bad = offset < 0
        gain[bad] = (y @ a[:, bad]) / np.maximum(1e-10, (a[:, bad] ** 2).sum(axis=0))
        offset[bad] = 0
        loss = ((a * gain + offset - y[:, None]) ** 2).mean(axis=0)
        k = loss.argmin()
        return error(diffuse[:, k] * gain[k] + offset[k])

    return error(plane), curved(1), curved(-1)


def decide(errors):
    flat, outward, inward = errors
    best = min(outward, inward)
    if min(errors) > 0.022:
        return "poor_fit"
    if flat <= 0.003 and best + 0.001 >= flat:
        return "flat"
    if best + 0.002 >= flat or best > 0.75 * flat:
        return "uncertain"
    if abs(outward - inward) < 0.002:
        return "unsigned"
    return "convex" if outward < inward else "concave"


def connected(im, circle):
    """Exclude interior regions separated from the center by a strong edge."""
    x, y, r = circle
    yy, xx = np.indices(im.shape)
    dist = (xx - x) ** 2 + (yy - y) ** 2
    inside = dist < (0.70 * r) ** 2
    edge = cv.morphologyEx(im, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    region = (edge <= 22) & inside
    _, labels = cv.connectedComponents(region.astype(np.uint8))
    k = np.bincount(labels[(dist < (0.2 * r) ** 2) & region])
    if not len(k):
        return np.zeros(inside.sum(), bool)
    return labels[inside] == k.argmax()


def compare(im, circle, known=None, mask=None):
    data = samples(im, *circle)
    if mask is not None:
        data = tuple(a[mask] for a in data)
    upper = lights()
    # Include both signs of the image-plane light direction for the blind fit.
    free = np.vstack([upper, upper * [-1, -1, 1]])
    trials = {"blind": free, "above": upper}
    if known is not None:
        trials["known"] = np.asarray(known).reshape(1, 3)
    results = {}
    for key, grid in trials.items():
        errors = score_shape(*data, grid)
        results[key] = (decide(errors), *errors)
    return results


def relative(first, second):
    """Compare opposite-point contrasts under a shared light and positive gains."""

    def direction(image):
        y, x = np.indices(image.shape)
        mid = (len(image) - 1) / 2
        u, v = x - mid, y - mid
        keep = np.hypot(u, v) < 0.27 * len(image)
        diff = image.astype(float) - image[::-1, ::-1]
        return np.array([(diff[keep] * a[keep]).mean() for a in (u, v)]) / mid

    a, b = direction(first), direction(second)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if min(na, nb) < 0.5:
        return "weak"
    corr = a @ b / (na * nb)
    if abs(corr) < 0.94:
        return "inconsistent"
    return "same" if corr > 0 else "opposite"
