"""Validate ownership with and without image evidence on the FLAME render split."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from joint import bridge, joint, write_table
from PIL import Image
from portrait.volume import corr
from portrait.volume import solve as portrait
from scipy.ndimage import gaussian_filter, minimum_filter


def measure(job):
    args, row = job
    path = args.heads / "data/flame-comfy-dns-1000-v2" / (row["key"] + "-source.png")
    with Image.open(path) as im:
        distance = portrait(bridge(), im)[0]
        t = np.arange(256, dtype=np.float32) / 255
        rgb = np.where(t <= 0.04045, t / 12.92, ((t + 0.055) / 1.055) ** 2.4)[
            np.asarray(im.convert("RGB"))
        ]
    base = joint(rgb, distance, 0)
    new = joint(rgb, distance, 0.25)
    with Image.open(args.audit / "geometry" / row["conditioning_image"]) as control:
        truth = np.asarray(control)[:, :, 0] / 255
    mask = truth > 0
    sigma = max(1, round(min(mask.shape) / 128))
    interior = minimum_filter(mask, size=8 * sigma + 1)

    def residual(field):
        return (field - gaussian_filter(field, sigma))[interior]

    target = residual(truth)
    result = {"key": row["key"], "lighting": new[4]}
    for name, z in [("portrait", distance), ("depth", base[2]), ("joint", new[2])]:
        result[name] = corr(-z[mask], truth[mask])
        result[name + "_detail"] = corr(residual(-z), target)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("heads", "audit", "csv"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    args = parser.parse_args()
    with (args.audit / "geometry/review.jsonl").open() as f:
        data = [r for r in map(json.loads, f) if r["partition"] == args.split]
    with ProcessPoolExecutor(5) as pool:
        write_table(args.csv, pool.map(measure, ((args, r) for r in data)))
    # Resample identities together with all their views. Each draw estimates
    # the paired mean difference across views, retaining cluster sizes.
    with args.csv.open() as f:
        rows = list(csv.DictReader(f))
    for suffix in ("", "_detail"):
        groups = {}
        for row in rows:
            identity = row["key"].rsplit("-", 1)[0]
            delta = float(row["joint" + suffix]) - float(row["depth" + suffix])
            if np.isfinite(delta):
                groups.setdefault(identity, []).append(delta)
        stats = np.asarray([(sum(v), len(v)) for v in groups.values()])
        rng = np.random.default_rng(42)
        samples = stats[rng.integers(len(stats), size=(10000, len(stats)))].sum(axis=1)
        interval = np.percentile(samples[:, 0] / samples[:, 1], [2.5, 97.5])
        print(
            "Mean correlation change" + suffix,
            stats[:, 0].sum() / stats[:, 1].sum(),
            interval,
        )
