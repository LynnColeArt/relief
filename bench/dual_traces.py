"""G54–55. Locate candidate tributaries and divides without a height field."""

import cv2 as cv
import numpy as np
from diffusion_score import smooth
from scipy.ndimage import distance_transform_edt, label


def thin(mask):
    """Parallel two-pass Zhang-Suen thinning, using a ring lookup table."""
    bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
    transitions = (bits & ~np.roll(bits, 1, axis=1)).sum(1)
    n = bits.sum(1)
    allowed = (transitions == 1) & (n >= 2) & (n <= 6)
    up, right, down, left = bits[:, ::2].T
    rules = [
        allowed & ~(right & down & (up | left)),
        allowed & ~(up & left & (right | down)),
    ]
    kernel = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], np.float32)
    a = mask.astype(np.uint8)
    while True:
        before = a.sum()
        for rule in rules:
            code = cv.filter2D(a, -1, kernel, borderType=cv.BORDER_CONSTANT)
            a[rule[code]] = 0
        if a.sum() == before:
            return a.astype(bool)


def trace(response):
    mask = response > np.percentile(response, 75)
    labels, n = label(mask, np.ones((3, 3)))
    large = np.bincount(labels.ravel(), minlength=n + 1) >= 35
    large[0] = False
    mask = large[labels]
    return thin(mask), distance_transform_edt(mask)


def drainage(gray):
    # Dark lines relative to local banks. No light direction or ridge input.
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17))
    a = smooth(gray, 1.5)
    return trace(cv.morphologyEx(a, cv.MORPH_CLOSE, disk) - a)


def crests(signal):
    # Shadow to sunlit transition across the crest under a southern light.
    return trace(sum(s * np.gradient(smooth(signal, s), axis=0) for s in (2, 4, 7)))


def arms(lines, width, radius=8):
    """Collapse branch pixels, require three distinct exits on an outer ring."""
    count = cv.filter2D(
        lines.astype(np.uint8), -1, np.ones((3, 3)), borderType=cv.BORDER_CONSTANT
    )
    _, _, _, centers = cv.connectedComponentsWithStats(
        (lines & (count >= 4)).astype(np.uint8)
    )
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    disk = np.hypot(y, x) <= radius + 0.5
    ring = disk & (np.hypot(y, x) >= radius - 1)
    result = []
    for j, i in np.rint(centers[1:]).astype(int):
        if not (12 <= i < lines.shape[0] - 12 and 12 <= j < lines.shape[1] - 12):
            continue
        crop = np.s_[i - radius : i + radius + 1, j - radius : j + radius + 1]
        groups, _ = label(lines[crop] & disk, np.ones((3, 3)))
        root = groups[radius, radius]
        if not root:
            continue
        exits, n = label((groups == root) & ring, np.ones((3, 3)))
        if n != 3:
            continue
        endpoints = []
        for k in range(1, 4):
            a = exits == k
            endpoints.append([i + y[a].mean(), j + x[a].mean(), width[crop][a].mean()])
        result.append([[i, j, 0], *endpoints])
    return np.array(result).reshape(-1, 4, 3)


def vote(forks):
    # The two tributaries should approach from a similar direction.
    v = forks[:, 1:, :2] - forks[:, :1, :2]
    unit = v / np.linalg.norm(v, axis=2, keepdims=True)
    angle = -(unit * unit.sum(1, keepdims=True)).sum(2)
    width = forks[:, 1:, 2]
    width = width / width.mean(1, keepdims=True)
    return {"angle": angle, "width": width, "joint": angle + width}
