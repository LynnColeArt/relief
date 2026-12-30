"""G24. Preserve broad depth while discounting unstable detail from one RGB image."""

import cv2 as cv
import numpy as np
import torch
from geometry_fit import joint, reconstruct
from junction_audit import stage
from ownership_votes import owned
from plane_lab import fit


def hypotheses(node, source):
    image = torch.from_numpy(source.astype("f") / 255)[None]
    levels = {s: stage(node, image[0], s) for s in (256, 384, 512)}
    rgb, maps, _ = reconstruct(node, source, image, levels)
    base = owned(maps, levels).clip(0, 1)
    flipped = (
        node.ReliefNatural()
        .reconstruct(image, "sRGB", "auto flipped", -135, 0.65, 16, 512)[0][0, :, :, 0]
        .numpy()
    )
    other = joint(maps["surface"] + levels[512][2], flipped)
    light = owned({**maps, "single": other}, levels).clip(0, 1)
    pooled = owned({**maps, "single": maps["joint"]}, levels).clip(0, 1)
    mirror = 1 - fit(node, source[:, ::-1].copy())[:, ::-1]
    return rgb, [base, light, pooled, mirror]


def bands(z):
    mid = cv.GaussianBlur(z, (0, 0), 2)
    low = cv.GaussianBlur(z, (0, 0), 9)
    return low, mid - low, z - mid


def agreement(b, probe):
    def smooth(a):
        return cv.GaussianBlur(a, (0, 0), 3)

    # Symmetric signed agreement, with a one-level noise floor.
    floor = (1 / 255) ** 2
    return (
        (2 * smooth(b * probe) + floor) / (smooth(b * b + probe * probe) + floor)
    ).clip(0, 1)


def combine(estimates):
    parts = [bands(z) for z in estimates]
    low = parts[0][0]
    adaptive = low.copy()
    uniform = low.copy()
    weights = []
    for i in (1, 2):
        b = parts[0][i]
        # Repeated variants of the same image cannot independently confirm it.
        support = np.minimum.reduce([agreement(b, part[i]) for part in parts[1:]])
        weight = 0.25 + 0.75 * support
        adaptive += weight * b
        scale = np.sqrt(np.sum((weight * b) ** 2) / max(1e-16, np.sum(b * b)))
        uniform += scale * b
        weights.append(weight)
    confidence = np.minimum(*weights)
    return {
        "base": estimates[0],
        "adaptive": adaptive.clip(0, 1),
        "uniform": uniform.clip(0, 1),
    }, confidence


def coherence(z):
    y, x = np.gradient(cv.GaussianBlur(z, (0, 0), 0.7))

    def blur(a):
        return cv.GaussianBlur(a, (0, 0), 4)

    return np.hypot(blur(x * x - y * y), 2 * blur(x * y)) / (
        blur(x * x + y * y) + (1 / 255) ** 2
    )


def protect(z, adaptive):
    # Only restore detail removed by G24, smoothly near aligned ridges.
    support = coherence(z).clip(0, 1)
    return adaptive + support * (z - adaptive)
