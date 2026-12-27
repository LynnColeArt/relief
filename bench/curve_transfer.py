"""Synthetic shadow probes on surfaces derived from measured DiLiGenT normals."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from cast_lab import save
from curve_receiver import H, W, curvature, rms, templates, trial
from scipy.io import loadmat


def integrate(gx, gy):
    # D^T D h = D^T g, free boundary, zero-mean gauge.
    h, w = gx.shape
    rhs = np.zeros((h, w), float)
    u = (gx[:, 1:] + gx[:, :-1]) / 2
    v = (gy[1:] + gy[:-1]) / 2
    rhs[:, 1:] += u
    rhs[:, :-1] -= u
    rhs[1:] += v
    rhs[:-1] -= v
    denom = (
        4
        - 2 * np.cos(np.pi * np.arange(h)[:, None] / h)
        - 2 * np.cos(np.pi * np.arange(w) / w)
    )
    denom[0, 0] = np.inf
    return cv.idct(cv.dct(rhs) / denom)


def patches(normals):
    safe = (normals[:, :, 2] > 0.45).astype("uint8")
    valid = cv.erode(
        safe, np.ones((36, 48), "uint8"), borderType=cv.BORDER_CONSTANT, borderValue=0
    )
    for _ in range(3):
        if not valid.any():
            break
        y, x = np.unravel_index(
            cv.distanceTransform(valid, cv.DIST_L2, 3).argmax(), valid.shape
        )
        valid[max(0, y - 35) : y + 36, max(0, x - 47) : x + 48] = 0
        n = normals[y - 18 : y + 18, x - 24 : x + 24]
        z = integrate(-n[:, :, 0] / n[:, :, 2], n[:, :, 1] / n[:, :, 2])
        z = cv.resize(z, (W, H), interpolation=cv.INTER_CUBIC) * 4
        z -= z.mean()
        factor = min(1, 22 / abs(z).max(), 0.7 / abs(np.gradient(z, axis=1)).max())
        yield x, y, factor, (z * factor).astype("f")


def bands(z):
    h = curvature(z)
    for sigma in (0, 4, 8, 16):
        blur = (
            h
            if sigma == 0
            else np.stack([cv.GaussianBlur(c, (0, 0), sigma) for c in h])
        )
        yield blur[:, 16:-16, 16:-16]


def run(archive, source, out):
    with np.load(source) as masks:
        library = [masks[k] for k in masks.files]
    results = []
    with ZipFile(archive) as z:
        files = sorted(
            f
            for f in z.namelist()
            if f.startswith("DiLiGenT/pmsData/") and f.endswith("/Normal_gt.mat")
        )
        for i, f in enumerate(files):
            normals = loadmat(z.open(f))["Normal_gt"]
            for j, (x, y, factor, height) in enumerate(patches(normals)):
                seed = (3 * i + j) % 24
                for row, _, estimate in trial(
                    seed, f.split("/")[-2], height, 0.65, templates(library, seed)
                ):
                    for sigma, a, b in zip(
                        (0, 4, 8, 16), bands(height), bands(estimate)
                    ):
                        row[f"error_s{sigma}"] = rms(a - b) / rms(a)
                    results.append(dict(cx=x, cy=y, scale=factor, **row))
    save(out / "transfer.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("templates", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.archive, args.templates, args.output)
