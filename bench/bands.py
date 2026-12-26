"""Compare B6, original multiscale and frequency-separated refinement."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from boundary import linear
from joint import bridge, joint, write_table
from multiscale_heads import project, refine
from PIL import Image, ImageOps
from portrait.volume import corr
from portrait.volume import solve as portrait
from references import read
from scipy.ndimage import gaussian_filter, minimum_filter


def evaluate(im, lean=False):
    rgb = linear[np.asarray(im.convert("RGB"))]
    z, mask = portrait(bridge(), im)[:2]
    base = joint(rgb, z, 0.25, passes=4, structural="off" if lean else "joint")[2]
    maps = {"base": base}
    maps["legacy"] = refine(rgb, joint(rgb, z, 0.25)[2], mask, 3)[0]
    maps["blur"] = refine(rgb, base, mask, 0)[0]
    for method in ("original", "middle", "separated"):
        maps[method], stats = refine(rgb, base, mask, 3, bands=method)
    return maps, stats


def score(key, root, maps, stats):
    truth, mask, face, extent = project(root, key)
    dy, dx = np.gradient(truth * len(mask))
    region = (
        face
        & minimum_filter(mask, size=33)
        & minimum_filter(np.hypot(dx, dy) < 2, size=9)
    )

    def hp(z, s):
        return (z - gaussian_filter(z, s))[region]

    def rms(x):
        return 2000 * extent * np.sqrt(np.mean(x * x))

    fine = hp(truth, 2)
    mid = hp(truth, 4)
    result = {
        "key": key,
        "used": int(stats[3]),
        "light_x": stats[0],
        "light_y": stats[1],
        "signal_mm": rms(fine),
    }
    for name, fit in maps.items():
        z = -fit.astype(float)
        x = hp(z, 2)
        result[name + "_global_r"] = corr(z[mask], truth[mask])
        result[name + "_mid"] = corr(hp(z, 4), mid)
        result[name + "_fine"] = corr(x, fine)
        result[name + "_error_mm"] = rms(x - fine)
        result[name + "_excess"] = rms(x - fine) - rms(fine)
    return result


def head(job):
    args, key = job
    with Image.open(
        args.root / "data/flame-comfy-dns-1000-v2" / (key + "-source.png")
    ) as im:
        maps, stats = evaluate(im, args.lean)
    return score(key, args.root, maps, stats)


def ref(job):
    args, row = job
    with read(args.root / row["name"]) as source:
        source.thumbnail((512, 512))
        im = ImageOps.exif_transpose(source).convert("RGB")
    maps, stats = evaluate(im, args.lean)
    small, low = evaluate(
        im.resize(tuple(round(s * 0.75) for s in im.size), Image.Resampling.LANCZOS),
        args.lean,
    )
    result = {"id": row["id"], "used": int(stats[3]), "small_used": int(low[3])}
    for name, z in maps.items():
        resized = np.asarray(
            Image.fromarray(small[name]).resize(im.size, Image.Resampling.BILINEAR)
        )
        result[name + "_resize"] = np.mean(abs(z - resized), dtype=float)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("heads", "refs"))
    for key in ("root", "audit", "csv"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--lean",
        action="store_true",
        help="Use B3 alone with no structural feedback or correspondence",
    )
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.mode == "heads":
        with (args.audit / "geometry/review.jsonl").open() as f:
            jobs = [
                (args, r["key"]) for r in map(json.loads, f) if r["partition"] == "test"
            ]
        worker = head
    else:
        with (args.audit / "results.csv").open() as f:
            jobs = [(args, r) for r in csv.DictReader(f) if r["changed"]]
        worker = ref
    with ProcessPoolExecutor(args.workers) as pool:
        write_table(args.csv, pool.map(worker, jobs))
