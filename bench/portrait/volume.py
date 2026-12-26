"""Evaluate Relief portrait depth against renderer projections."""

import argparse
import csv
import ctypes as ct
import json
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image


@cache
def kernel(path):
    lib = ct.CDLL(str(path.resolve()))
    plane = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    lib.relief_portrait.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        plane,
        ct.c_void_p,
        ct.c_float,
        ct.c_float,
        plane,
        plane,
        plane,
        plane,
    ]
    lib.relief_portrait.restype = ct.c_char_p
    lib.relief_spectral.argtypes = [
        ct.c_size_t,
        plane,
        np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS"),
    ]
    lib.relief_spectral.restype = None
    return lib


def solve(lib, image, mask=None, contrast=0.09, detail=0.045):
    rgb = np.asarray(image.convert("RGB"))
    srgb = np.arange(256, dtype=np.float32) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    w, h = image.size
    planes = np.empty((4, h, w), np.float32)
    if mask is not None:
        mask = np.ascontiguousarray(mask, dtype=np.float32)
        if mask.shape != (h, w):
            raise ValueError("mask size")
    status = lib.relief_portrait(
        w,
        h,
        linear[rgb],
        None if mask is None else mask.ctypes.data,
        contrast,
        detail,
        *planes,
    ).decode()
    if status not in (
        "estimated",
        "supplied_mask",
        "no_boundary",
        "uncertain_boundary",
    ):
        raise ValueError(status)
    return (*planes, status)


def spectral(lib, z):
    colors = np.empty((*z.shape, 3), np.uint8)
    lib.relief_spectral(z.size, z, colors)
    return Image.fromarray(colors)


def corr(a, b):
    if not a.std() or not b.std():
        return float("nan")
    return np.corrcoef(a.ravel(), b.ravel())[0, 1]


def assess(args):
    with (args.audit / "geometry/review.jsonl").open() as f:
        rows = [r for r in map(json.loads, f) if r["partition"] == args.split]
    with args.csv.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "key",
                "kind",
                "iou",
                "prior",
                "volume",
                "full",
                "status",
                "base",
                "base_detail",
                "detail",
            ]
        )
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(5) as pool:
            for batch in pool.map(evaluate, [(args, r) for r in rows]):
                writer.writerows(batch)


def evaluate(job):
    args, row = job
    lib = kernel(args.library)
    results = []
    key = row["key"]
    truth = (
        np.array(Image.open(args.audit / "geometry" / row["conditioning_image"]))[
            :, :, 0
        ]
        / 255
    )
    mask = truth > 0
    for kind, path in [
        ("render", args.root / "data/flame-comfy-dns-1000-v2" / (key + "-source.png")),
        ("candidate", args.root / row["image"]),
    ]:
        with Image.open(path) as im:
            z, a, local, _, status = solve(lib, im)
            base, *_ = solve(lib, im, detail=0)
        # Exclude the silhouette from the entire Gaussian footprint.
        from scipy.ndimage import gaussian_filter, minimum_filter

        sigma = max(1, round(min(z.shape) / 128))
        interior = minimum_filter(mask, size=8 * sigma + 1)

        def residual(field, sigma=sigma, interior=interior):
            return (field - gaussian_filter(field, sigma))[interior]

        reference = residual(truth)
        detected = a >= 0.5
        iou = np.sum(mask & detected) / np.sum(mask | detected)
        results.append(
            [
                key,
                kind,
                iou,
                corr(local[mask], truth[mask]),
                corr(-z[mask], truth[mask]),
                corr(-z, truth),
                status,
                corr(-base[mask], truth[mask]),
                corr(residual(-base), reference),
                corr(residual(-z), reference),
            ]
        )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("library", "root", "audit", "csv"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    assess(parser.parse_args())
