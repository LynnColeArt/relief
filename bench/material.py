"""Paired mask and reflectance ablation with the B3 separated pipeline."""

import argparse
import csv
import ctypes as ct
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from bands_stress import observations
from boundary import linear
from joint import bridge, joint, write_table
from multiscale_heads import project, refine
from PIL import Image, ImageOps
from portrait.volume import corr
from portrait.volume import solve as portrait
from references import read
from scipy.ndimage import gaussian_filter, minimum_filter


@cache
def native():
    fn = bridge().relief_material
    plane = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        plane,
        plane,
        ct.c_uint8,
        ct.c_uint8,
        plane,
        plane,
        plane,
    ]
    fn.restype = ct.c_char_p
    return fn


def prepare(rgb, alpha, fix, filtering):
    out = np.empty_like(rgb)
    mask = np.empty_like(alpha)
    stats = np.empty(4, np.float32)
    status = native()(*mask.shape[::-1], rgb, alpha, fix, filtering, out, mask, stats)
    if status != b"ok":
        raise ValueError(status)
    return out, mask, stats


def run(rgb, mask):
    h, w = mask.shape
    planes = np.empty((4, h, w), np.float32)
    status = bridge().relief_portrait(w, h, rgb, mask.ctypes.data, 0.09, 0.045, *planes)
    if status != b"supplied_mask":
        raise ValueError(status)
    z = joint(rgb, planes[0], 0.25, passes=4)[2]
    return refine(rgb, z, mask, 3, bands="separated")


def variants(im):
    rgb = linear[np.asarray(im.convert("RGB"))]
    alpha = portrait(bridge(), im)[1]
    saved = {}
    for name, fix, filtering in (
        ("base", 0, 0),
        ("mask", 1, 0),
        ("paint", 0, 1),
        ("both", 1, 1),
    ):
        clean, m, stats = prepare(rgb, alpha, fix, filtering)
        key = (fix if not np.array_equal(m, alpha) else 0, filtering if stats[3] else 0)
        if key not in saved:
            saved[key] = run(clean, m)
        z, light = saved[key]
        yield name, z, m, stats, light


def measure(job):
    root, key, mode = job
    truth, mask, face, extent = project(root, key)
    dy, dx = np.gradient(truth * len(mask))
    region = (
        face
        & minimum_filter(mask, size=33)
        & minimum_filter(np.hypot(dx, dy) < 2, size=9)
    )

    def hp(z):
        return (z - gaussian_filter(z, 2))[region]

    def rms(x):
        return 2000 * extent * np.sqrt(np.mean(x * x))

    target = hp(truth)
    if mode != "heads":
        inputs = observations(truth, mask, mode == "validation")
    else:
        with Image.open(
            root / "data/flame-comfy-dns-1000-v2" / (key + "-source.png")
        ) as im:
            inputs = [(-1, False, im.convert("RGB"))]
    rows = []
    for angle, painted, im in inputs:
        row = {
            "key": key,
            "angle": angle,
            "painted": int(painted),
            "signal": rms(target),
        }
        for name, z, m, stats, light in variants(im):
            est = m >= 0.5
            x = hp(-z.astype(float))
            values = {
                "error": rms(x - target),
                "fine": corr(x, target),
                "global": corr(-z[mask], truth[mask]),
                "iou": (est & mask).sum() / (est | mask).sum(),
                "holes": (region & ~est).sum(),
                "used": int(light[3]),
                "repair": int(stats[0]),
                "amplitude": stats[3],
            }
            row.update({name + "_" + k: v for k, v in values.items()})
        rows.append(row)
    return rows


def reference(job):
    root, row = job
    with read(root / row["name"]) as source:
        source.thumbnail((512, 512))
        im = ImageOps.exif_transpose(source).convert("RGB")
    result = {"id": row["id"]}
    for name, z, m, stats, light in variants(im):
        if name == "base":
            base = z
        result.update(
            {
                name + "_change": np.mean(abs(z - base)),
                name + "_coverage": m.mean(),
                name + "_amplitude": stats[3],
                name + "_repair": stats[0],
                name + "_used": int(light[3]),
            }
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("stress", "heads", "refs", "validation"))
    for k in ("root", "manifest", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    with args.manifest.open() as f:
        rows = (
            [r for r in map(json.loads, f) if r["partition"] == "validation"]
            if args.mode == "validation"
            else list(csv.DictReader(f))
        )
    with ProcessPoolExecutor(args.workers) as pool:
        if args.mode == "refs":
            write_table(
                args.out,
                pool.map(reference, ((args.root, r) for r in rows if r["changed"])),
            )
        else:
            jobs = [
                (args.root, r["key"], args.mode)
                for r in rows
                if args.mode == "heads" or r["key"].endswith("v00")
            ]
            write_table(args.out, (r for rows in pool.map(measure, jobs) for r in rows))
