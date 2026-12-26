"""Paired floating-depth evaluation on the rendered head cohort."""

import argparse
import csv
import ctypes as ct
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from joint import bridge, joint
from PIL import Image
from portrait.encode import model
from portrait.volume import corr, solve
from scipy.ndimage import distance_transform_edt, gaussian_filter, minimum_filter


def refine(rgb, z, m, levels, light=None, bands="original"):
    fn = bridge().relief_bands
    plane = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        plane,
        plane,
        plane,
        ct.c_uint8,
        ct.c_uint8,
        ct.c_float,
        ct.c_float,
        ct.c_uint8,
        plane,
        plane,
    ]
    fn.restype = ct.c_char_p
    out = np.empty_like(z)
    stats = np.zeros(4, np.float32)
    status = fn(
        *z.shape[::-1],
        rgb,
        z,
        m,
        levels,
        light is not None,
        *(light or (0, 0)),
        ("original", "middle", "separated").index(bands),
        out,
        stats,
    )
    if status != b"ok" or not np.isfinite(out).all():
        raise ValueError(status)
    return out, stats


def project(root, key):
    config, t, faces, basis, rotation, raster = model(root)
    controls = root / "data/flame-comfy-dns-1000-v2"
    beta = json.loads(
        (controls / (key.rsplit("-", 1)[0] + "-identity.json")).read_bytes()
    )["beta"]
    v = t + np.einsum("vck,k->vc", basis, beta)
    R = rotation(
        *json.loads((controls / (key + ".json")).read_bytes())["yaw_pitch_roll_degrees"]
    )
    side = config["size"]
    centre = np.array(config["camera_centre_m"])
    extent = config["camera_extent_m"]
    x, y, z = ((v - centre) @ R.T / extent).T
    points = np.column_stack(((x + 1) * (side - 1) / 2, (1 - y) * (side - 1) / 2, z))
    depth, _ = raster(points, faces, np.ones_like(v), side)
    mask = np.isfinite(depth)
    truth = np.where(mask, (1 + depth) / 2, 0)
    with Image.open(controls / (key + "-depth.png")) as ref:
        np.testing.assert_array_equal(np.rint(truth * 255), np.asarray(ref))
    j, i = np.nonzero(mask)
    coords = np.column_stack(
        (2 * i / (side - 1) - 1, 1 - 2 * j / (side - 1), depth[mask])
    )
    a, b, c = (coords @ R * extent + centre).T
    face = np.zeros_like(mask)
    face[mask] = (np.abs(a) < 0.055) & (b > -0.065) & (b < 0.045) & (c > 0.015)
    return truth, mask, face, extent


def recover(im):
    z, m = solve(bridge(), im)[:2]
    t = np.arange(256, dtype=np.float32) / 255
    rgb = np.where(t <= 0.04045, t / 12.92, ((t + 0.055) / 1.055) ** 2.4)[
        np.asarray(im.convert("RGB"))
    ]
    prior = joint(rgb, z, 0.25)[2]
    return rgb, prior, m


def measure(job):
    args, key = job
    with Image.open(
        args.heads / "data/flame-comfy-dns-1000-v2" / (key + "-source.png")
    ) as im:
        rgb, z, m = recover(im)
    new, stats = refine(rgb, z, m, 3)
    result = {
        "key": key,
        "lx": stats[0],
        "ly": stats[1],
        "score": stats[2],
        "used": stats[3],
    }
    fields = {
        "joint": z,
        "blur": refine(rgb, z, m, 0)[0],
        "single": refine(rgb, z, m, 1)[0],
        "fixed": refine(rgb, z, m, 3, (-0.5, 0))[0],
        "multi": new,
    }
    score_fields(args, key, rgb, fields, result)
    return result


def score_fields(args, key, rgb, fields, result):
    truth, mask, face, extent = project(args.heads, key)
    interior = minimum_filter(mask, size=33)
    # Exclude jumps and steep grazing surfaces from the local face metric.
    dy, dx = np.gradient(truth * len(mask))
    region = face & interior & minimum_filter(np.hypot(dx, dy) < 2, size=9)
    result["pixels"] = int(region.sum())

    def hp(a, s=4):
        return a - gaussian_filter(a, s)

    legacy = hp(np.rint(truth * 255) / 255)[interior]
    target = hp(truth)
    fine = hp(truth, 2)
    mm = 2000 * extent

    def rms(x):
        return mm * np.sqrt(np.mean(x**2))

    result["signal"] = rms(target[region])
    for name, d in fields.items():
        residual = hp(-d.astype(float))
        result[name] = corr(-d[mask], truth[mask])
        result[name + "_legacy"] = corr(residual[interior], legacy)
        result[name + "_all"] = corr(residual[interior], target[interior])
        result[name + "_face"] = corr(residual[region], target[region])
        result[name + "_fine"] = corr(hp(-d.astype(float), 2)[region], fine[region])
        result[name + "_error"] = rms((residual - target)[region])
    if args.examples and key in args.examples:
        np.savez(
            key + ".npz",
            input=np.sqrt(rgb),
            truth=truth,
            region=region,
            **{k: 1 - v for k, v in fields.items()},
        )
    if args.relight and key.endswith("v00"):
        for angle, data in relit(truth, mask):
            re, fit = refine(*data, 3)
            result[f"angle{angle}"] = (
                np.degrees(np.arctan2(fit[1], fit[0]))
                if fit[3] and np.any(fit[:2])
                else np.nan
            )
            fixed = refine(*data, 3, (-0.5, 0))[0]
            result[f"fixed{angle}"] = corr(
                hp(-fixed.astype(float))[region], target[region]
            )
            result[f"detail{angle}"] = corr(
                hp(-re.astype(float))[region], target[region]
            )
    return truth, mask, region


def relit(truth, mask):
    # New synthetic observations. Keep the native inference path unchanged.
    indices = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    q, p = np.gradient(gaussian_filter(truth[tuple(indices)], 1) * (len(mask) - 1))
    for angle in (0, 90, 180, 270):
        a = np.radians(angle)
        diffuse = (1 - 0.7 * (p * np.cos(a) + q * np.sin(a))) / np.sqrt(
            1.49 * (1 + p * p + q * q)
        )
        shade = 0.2 + 0.7 * np.maximum(0, diffuse)
        color = shade[..., None] * np.array([0.8, 0.59, 0.46])
        color[~mask] = 0.08
        data = recover(Image.fromarray(np.rint(255 * color).astype(np.uint8)))
        yield angle, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("heads", "audit", "csv"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--examples", nargs="*")
    parser.add_argument("--relight", action="store_true")
    args = parser.parse_args()
    with (args.audit / "geometry/review.jsonl").open() as f:
        keys = [r["key"] for r in map(json.loads, f) if r["partition"] == "test"]
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(measure, ((args, k) for k in keys)))
    with args.csv.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
