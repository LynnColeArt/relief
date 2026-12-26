"""Paired transport ablation on the joint solver's references and render split."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from joint import bridge, joint, write_table
from ownership import occlusion, overlap, probe, stability
from PIL import Image, ImageOps
from portrait.volume import corr
from portrait.volume import solve as portrait
from references import read
from scene import solve

t = np.arange(256, dtype=np.float32) / 255
linear = np.where(t <= 0.04045, t / 12.92, ((t + 0.055) / 1.055) ** 2.4)


# Uniform attenuation by the minimum multiplier leaves merge order intact.
variants = {"base_": {}, "new_": {"transport": 1}, "weak_": {"boundary": 0.30 * 0.2**2}}


def selection_cost(candidate, prior):
    """Compare final maps without a tree-dependent merge history or labels."""
    _, _, fit, stats, *_ = candidate
    residual = np.mean(np.square(fit - prior, dtype=np.float64))
    return (
        1000 * residual / float(np.float32(0.10)) ** 2
        + stats[2]
        + 2.2 * stats[3]
        + 4.5 * stats[4]
    )


def compare(rgb, prior, args):
    if args.reassign:
        from reassignment import validate

        maps = {
            name: joint(rgb, prior, 0.25, passes=count)
            for name, count in (("base_", 0), ("one_", 1), ("four_", 4))
        }
        validate(maps)
        return maps
    staged = args.stages
    configs = (
        variants
        if not staged
        else {
            "base_": {},
            "order_": {"transport": 1, "stage": "construction"},
            "prune_": {"transport": 1, "stage": "pruning"},
            "both_": {"transport": 1},
        }
    )
    maps = {key: joint(rgb, prior, 0.25, **opts) for key, opts in configs.items()}
    if staged:
        # Within each pair, only construction differs. Prefer standard order on ties.
        for key, first, second in [
            ("pick_", "base_", "order_"),
            ("defer_", "prune_", "both_"),
        ]:
            maps[key] = min(
                (maps[first], maps[second]), key=lambda m: selection_cost(m, prior)
            )
        native = joint(rgb, prior, 0.25, transport=1, stage="compete")
        for got, expected in zip(native, maps["defer_"]):
            np.testing.assert_array_equal(got, expected)
    return maps


def partitions(im, args, prior=None):
    rgb = linear[np.asarray(im)]
    if prior is None:
        prior = solve(bridge(), rgb, 0.65)[0]
    return compare(rgb, prior, args)


def metrics(ids, mask):
    fg = np.bincount(ids[mask], minlength=int(ids.max()) + 1).astype(float)
    bg = np.bincount(ids[~mask], minlength=len(fg))
    keep = fg @ (fg - 1) / (fg.sum() * (fg.sum() - 1))
    leak = fg @ bg / (fg.sum() * bg.sum())
    return {
        "iou": overlap(ids, mask)[0],
        "keep": keep,
        "leak": leak,
        "balanced": (1 + keep - leak) / 2,
    }


def head(job):
    args, row = job
    key = row["key"]
    with Image.open(
        args.root / "data/flame-comfy-dns-1000-v2" / (key + "-source.png")
    ) as im:
        image = im.convert("RGB")
        maps = partitions(image, args, portrait(bridge(), im)[0])
    with Image.open(args.audit / "geometry" / row["conditioning_image"]) as control:
        truth = np.asarray(control)[:, :, 0] / 255
    mask = truth > 0
    result = {"key": key}
    if args.reassign:
        from reassignment import geometry

        result.update(geometry(args.root, key, linear[np.asarray(image)], maps))
    for prefix, (ids, _, z, stats, *_) in maps.items():
        scores = metrics(ids, mask)
        scores.update(owners=stats[1], corr=corr(-z[mask], truth[mask]))
        result.update({prefix + k: v for k, v in scores.items()})
    if args.stages:
        result.update(choices(maps))
    return result


def choices(maps):
    return {
        "picked_order": int(maps["pick_"] is maps["order_"]),
        "picked_both": int(maps["defer_"] is maps["both_"]),
    }


def reference(job):
    args, row, points = job
    index = int(row["id"])
    with read(args.root / row["name"]) as source:
        source.thumbnail((512, 512))
        im = ImageOps.exif_transpose(source).convert("RGB")
    maps = partitions(im, args)
    small = partitions(
        im.resize(tuple(round(s * 0.75) for s in im.size), Image.Resampling.LANCZOS),
        args,
    )
    rgb, truth = occlusion(linear[np.asarray(im)], index)
    prior = solve(bridge(), rgb, 0.65)[0]
    result = {"id": index}
    insertions = compare(rgb, prior, args)
    for prefix, (inserted, *_) in insertions.items():
        ids = maps[prefix][0]
        scores = metrics(inserted, truth)
        scores.update(owners=maps[prefix][3][1], ari=stability(ids, small[prefix][0]))
        scores.update(
            zip(
                ["same", "different", "both"],
                probe(ids, points) if points else [""] * 3,
            )
        )
        result.update({prefix + k: v for k, v in scores.items()})
    if args.stages:
        result.update(choices(maps))
        result.update({"insert_" + k: v for k, v in choices(insertions).items()})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("heads", "refs"))
    for key in ("root", "audit", "csv"):
        p.add_argument(key, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--reassign",
        action="store_true",
        help="Compare 0, 1 and 4 local sweeps on a fixed tree",
    )
    mode.add_argument(
        "--stages",
        action="store_true",
        help="Run four transport placements and two competing-tree selectors",
    )
    p.add_argument("--probes", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.mode == "heads":
            with (args.audit / "geometry/review.jsonl").open() as f:
                data = [r for r in map(json.loads, f) if r["partition"] == "test"]
            rows = pool.map(head, ((args, r) for r in data))
        else:
            probes = {}
            if args.probes:
                with args.probes.open() as f:
                    for r in csv.DictReader(f):
                        probes[int(r["id"])] = [
                            (float(r[c + "x"]), float(r[c + "y"])) for c in "abc"
                        ]
            with (args.audit / "results.csv").open() as f:
                data = [r for r in csv.DictReader(f) if r["changed"]]
            rows = pool.map(
                reference, ((args, r, probes.get(int(r["id"]))) for r in data)
            )
        write_table(args.csv, rows)
