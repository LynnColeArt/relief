"""G51. Calibrated opposing and repeated-light controls on real DiLiGenT captures."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from identity_score import write
from scipy.io import loadmat


def select(lights):
    # Prefer balanced opposing illumination at moderate elevation.
    xy = lights[:, :2]
    cost = np.linalg.norm(xy[:, None, :] + xy[None, :, :], axis=2)
    off = abs(lights[:, 2] - 0.8)
    return np.unravel_index((cost + off[:, None] + off[None, :]).argmin(), cost.shape)


def angle(pair, a, b):
    diff = pair[0, :2] - pair[1, :2]
    if np.linalg.norm(diff) < 0.1:
        raise ValueError("No lighting baseline")
    direction = diff / np.linalg.norm(diff)
    left, right = pair[:, :2] @ direction
    return direction, np.arctan2(a * pair[1, 2] - b * pair[0, 2], b * left - a * right)


def measure(archive, prefix):
    def text(name):
        return np.loadtxt(archive.open(prefix + name + ".txt"))

    def image(name):
        return cv.imdecode(
            np.frombuffer(archive.read(prefix + name), np.uint8), cv.IMREAD_UNCHANGED
        )

    names = archive.read(prefix + "filenames.txt").decode().splitlines()
    intensities = text("light_intensities")
    lights = text("light_directions")
    i, j = select(lights)
    pair = lights[[i, j]]
    a, b = [(image(names[k])[:, :, ::-1] / intensities[k]).mean(2) for k in (i, j)]
    d, estimated = angle(pair, a, b)
    region = image("mask.png") > 0
    if region.ndim == 3:
        region = region[:, :, 0]
    # Single observation, uniform reflectance and median normal facing camera.
    direct = np.arctan((a / np.median(a[region]) - 1) * pair[0, 2] / (pair[0, :2] @ d))
    good = (
        region
        & (np.minimum(a, b) > 0.08 * np.maximum(a, b))
        & ((a + b) > np.median((a + b)[region]) * 0.1)
    )
    normals = loadmat(archive.open(prefix + "Normal_gt.mat"))["Normal_gt"]
    truth = np.arctan2(normals[:, :, :2] @ d, normals[:, :, 2])
    valid = region & (np.linalg.norm(normals, axis=2) > 0.99)

    def error(p, mask):
        return np.median(np.rad2deg(abs(p[mask] - truth[mask])))

    return {
        "object": prefix.split("/")[-2],
        "a": names[i],
        "b": names[j],
        "coverage": good[valid].mean(),
        "flat": error(np.zeros_like(a), valid & good),
        "single": error(direct, valid & good),
        "pair": error(estimated, valid & good),
        "all_pair": error(estimated, valid),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with ZipFile(a.archive) as z:
        write(
            a.out,
            [
                measure(z, f.removesuffix("Normal_gt.mat"))
                for f in sorted(z.namelist())
                if f.startswith("DiLiGenT/pmsData/") and f.endswith("/Normal_gt.mat")
            ],
        )
