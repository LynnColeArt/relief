"""B5/B6 ablation. Screen graph edges, blend structural predictions, then feed back."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from boundary import linear
from joint import bridge, joint, write_table
from ownership import overlap, probe, stability
from PIL import Image, ImageOps
from portrait.volume import solve as portrait
from reassignment import geometry
from references import read
from scene import solve

families = [
    "plane",
    "fold_x",
    "fold_y",
    "cylinder_x",
    "cylinder_y",
    "cap",
    "radial",
    "bilateral",
    "quadratic",
]
modes = {
    "base_": "linked",
    "gate_": "gate",
    "b5_": "primitive",
    "repeat_": "repeat",
    "b6_": "joint",
}


def evaluate(im, prior=None):
    rgb = linear[np.asarray(im)]
    if prior is None:
        prior = solve(bridge(), rgb, 0.65)[0]
    maps = {}
    info = {}
    for name, mode in modes.items():
        extra = np.zeros(11, np.uintp)
        maps[name] = joint(rgb, prior, 0.25, passes=4, structural=mode, extra=extra)
        info["coverage_" + mode] = extra[0] / prior.size
        info["links_" + mode] = extra[1]
        if mode in ("primitive", "joint"):
            info.update({mode + "_" + k: v for k, v in zip(families, extra[2:])})
    for key in ("gate_", "b5_"):
        np.testing.assert_array_equal(maps["base_"][0], maps[key][0])
    assert info["links_gate"] == info["links_primitive"] <= info["links_linked"]
    return rgb, maps, info


def head(job):
    args, row = job
    key = row["key"]
    with Image.open(
        args.root / "data/flame-comfy-dns-1000-v2" / (key + "-source.png")
    ) as im:
        rgb, maps, stats = evaluate(im.convert("RGB"), portrait(bridge(), im)[0])
    scores = geometry(args.root, key, rgb, maps, measure_signal=True)
    with Image.open(args.audit / "geometry" / row["conditioning_image"]) as im:
        mask = np.asarray(im)[:, :, 0] > 0
    for name, (ids, _, _, report, *_) in maps.items():
        scores[name + "iou"] = overlap(ids, mask)[0]
        scores[name + "owners"] = report[1]
    return {"key": key, **stats, **scores}


def ref(job):
    args, row, points = job
    with read(args.root / row["name"]) as source:
        source.thumbnail((512, 512))
        im = ImageOps.exif_transpose(source).convert("RGB")
    _, maps, stats = evaluate(im)
    small = evaluate(
        im.resize(tuple(round(s * 0.75) for s in im.size), Image.Resampling.LANCZOS)
    )[1]
    result = {"id": row["id"], **stats}
    for k, (ids, _, z, report, *_) in maps.items():
        resized = np.asarray(
            Image.fromarray(small[k][2]).resize(im.size, Image.Resampling.BILINEAR)
        )
        result[k + "resize"] = np.mean(abs(z - resized), dtype=float)
        result[k + "ari"] = stability(ids, small[k][0])
        result[k + "owners"] = report[1]
        result[k + "both"] = probe(ids, points)[2] if points else ""
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("heads", "refs"))
    for key in ("root", "audit", "csv"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--probes", type=Path)
    args = p.parse_args()
    if args.mode == "heads":
        with (args.audit / "geometry/review.jsonl").open() as f:
            jobs = [(args, r) for r in map(json.loads, f) if r["partition"] == "test"]
        worker = head
    else:
        probes = {}
        if args.probes:
            with args.probes.open() as f:
                for r in csv.DictReader(f):
                    probes[r["id"]] = [
                        (float(r[c + "x"]), float(r[c + "y"])) for c in "abc"
                    ]
        with (args.audit / "results.csv").open() as f:
            jobs = [
                (args, r, probes.get(r["id"]))
                for r in csv.DictReader(f)
                if r["changed"]
            ]
        worker = ref
    with ProcessPoolExecutor(args.workers) as pool:
        write_table(args.csv, pool.map(worker, jobs))
