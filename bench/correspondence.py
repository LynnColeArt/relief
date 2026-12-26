"""B4. Measure depth transfer with labels and all B3 fits held fixed."""

import argparse
import csv
import ctypes as ct
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from boundary import linear
from joint import bridge, joint, write_table
from PIL import Image, ImageOps
from portrait.volume import solve as portrait
from reassignment import geometry
from references import read
from scene import solve


@cache
def native():
    func = bridge().relief_correspondence
    plane = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    ids = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")
    stats = np.ctypeslib.ndpointer(np.uintp, flags="C_CONTIGUOUS")
    func.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        plane,
        plane,
        ids,
        plane,
        ct.c_uint8,
        plane,
        stats,
    ]
    func.restype = ct.c_char_p
    return func


def transfer(rgb, prior, ids, fit):
    maps = {"base_": fit}
    counts = np.empty(2, np.uintp)
    h, w = fit.shape
    for mode, prefix in enumerate(("local_", "shrink_", "linked_")):
        out = np.empty_like(fit)
        status = native()(w, h, rgb, prior, ids, fit, mode, out, counts)
        if status != b"ok":
            raise ValueError(status)
        assert np.all((out >= 0) & (out <= 1))
        maps[prefix] = out
    return maps, {"coverage": counts[0] / fit.size, "links": int(counts[1])}


def evaluate(im, prior=None):
    rgb = linear[np.asarray(im)]
    if prior is None:
        prior = solve(bridge(), rgb, 0.65)[0]
    ids, _, fit, *_ = joint(rgb, prior, 0.25, passes=4)
    maps, stats = transfer(rgb, prior, ids, fit)
    return rgb, ids, maps, stats


def head(job):
    args, row = job
    key = row["key"]
    with Image.open(
        args.root / "data/flame-comfy-dns-1000-v2" / (key + "-source.png")
    ) as im:
        rgb, ids, maps, stats = evaluate(im.convert("RGB"), portrait(bridge(), im)[0])
    scores = geometry(
        args.root,
        key,
        rgb,
        {p: (ids, None, z) for p, z in maps.items()},
        measure_signal=True,
    )
    # Labels are frozen, so omit invariant boundary counts.
    return {
        "key": key,
        **stats,
        **{k: v for k, v in scores.items() if not k.endswith(("split", "jump_cut"))},
    }


def ref(job):
    args, row = job
    with read(args.root / row["name"]) as source:
        source.thumbnail((512, 512))
        im = ImageOps.exif_transpose(source).convert("RGB")
    _, _, maps, stats = evaluate(im)
    small = evaluate(
        im.resize(tuple(round(s * 0.75) for s in im.size), Image.Resampling.LANCZOS)
    )[2]
    result = {"id": row["id"], **stats}
    for k, z in maps.items():
        resized = np.asarray(
            Image.fromarray(small[k]).resize(im.size, Image.Resampling.BILINEAR)
        )
        result[k + "resize"] = np.mean(abs(z - resized), dtype=float)
    return result


def panels():
    """Same evidence, two possible hidden depths behind a vertical occluder."""
    y, x = np.mgrid[:256, :256]
    for gap in (4, 8, 16, 24, 32):
        left = x < 128 - gap // 2
        right = x >= 128 + gap // 2
        middle = ~(left | right)
        ids = np.where(left, 0, np.where(right, 2, 1)).astype(np.uint32)
        rgb = np.repeat(
            np.where(middle, 0.8, 0.25).astype(np.float32)[..., None], 3, axis=2
        )
        prior = np.where(middle, 0.2, 0.45 + 0.1 * y / 255).astype(np.float32)
        fit = prior.copy()
        fit[left] += 0.04
        maps, _ = transfer(rgb, prior, ids, fit)
        band = right & (x < 128 + gap // 2 + 16)
        for direction in (1, -1):
            target = prior[band] + direction * 0.04
            result = {"gap": gap, "continuation": int(direction > 0)}
            for prefix, z in maps.items():
                result[prefix + "mae"] = np.mean(abs(z[band] - target))
            yield result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("heads", "refs"))
    for key in ("root", "audit", "csv"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.mode == "heads":
        with (args.audit / "geometry/review.jsonl").open() as f:
            rows = [r for r in map(json.loads, f) if r["partition"] == "test"]
        worker = head
    else:
        with (args.audit / "results.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["changed"]]
        worker = ref
    if args.mode == "refs":
        write_table(args.csv.with_name("panels.csv"), panels())
    with ProcessPoolExecutor(args.workers) as pool:
        write_table(args.csv, pool.map(worker, ((args, r) for r in rows)))
