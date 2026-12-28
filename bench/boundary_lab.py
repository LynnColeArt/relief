"""G5. Measure boundary recurrence, signed jumps and ordering independently."""

import argparse
from pathlib import Path

import numpy as np
import torch
from geometry_fit import reconstruct
from geometry_lab import PHOTOS
from identity_score import write
from junction_audit import stage
from persistent_edges import restore, support
from PIL import Image
from s0 import dilate, export, nodes, score
from s0_fixtures import cases
from s2 import inputs


def signed(truth, z):
    hits = found = actual = detected = 0
    for axis in (0, 1):
        for polarity in (-1, 1):
            a = np.diff(truth, axis=axis) * polarity > 0.08
            b = np.diff(z, axis=axis) * polarity > 0.08
            hits += (a & dilate(b)).sum()
            found += (b & dilate(a)).sum()
            actual += a.sum()
            detected += b.sum()
    return {
        "signed_recall": hits / max(1, actual),
        "signed_precision": found / max(1, detected),
    }


def fit(node, source):
    image = torch.from_numpy(source.astype("f") / 255)[None]
    levels = {s: stage(node, image[0], s) for s in (256, 384, 512)}
    rgb, maps, _ = reconstruct(node, source, image, levels)
    votes = support(levels)
    arms = {key: maps[key] for key in ("single", "joint", "protected")}
    for label, n in [("all", 0), ("persistent", 2), ("strict", 3)]:
        arms[label] = restore(maps["joint"], maps["surface"], votes, n)
    arms["local"] = restore(maps["single"], maps["surface"], votes)
    for arm, n in [("ungated", 0), ("bounded", 2), ("unanimous", 3)]:
        arms[arm] = restore(maps["single"], maps["surface"], votes, n, limit=0.035)
    return rgb, arms


def stress(out):
    node = nodes()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    originals = {name for name, _ in cases()}
    for name, f, source, _ in inputs():
        if name in originals:
            continue
        _, arms = fit(node, source)
        for arm, z in arms.items():
            z = z.clip(0, 1)
            rows.append(
                dict(
                    scene=name,
                    arm=arm,
                    probes=len(f.probes),
                    **score(f, 1 - z),
                    **signed(1 - f.distance, z),
                )
            )
    write(out / "stress.csv", rows)


def run(folder, out):
    node = nodes()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    fixtures = dict(cases())
    for name in (*PHOTOS, *fixtures):
        f = fixtures.get(name)
        source = (
            f.rgb
            if f
            else np.asarray(Image.open(folder / (name + ".png")).convert("RGB"))
        )
        rgb, arms = fit(node, source)
        Image.fromarray(rgb).save(out / f"{name}-source.png")
        for arm, z in arms.items():
            depth = np.ascontiguousarray(1 - z.clip(0, 1), dtype="f")
            export(node, out / f"{name}-{arm}", depth)
            if f:
                rows.append(
                    dict(
                        scene=name,
                        arm=arm,
                        **score(f, depth),
                        **signed(1 - f.distance, 1 - depth),
                    )
                )
        print(name, flush=True)
    write(out / "boundary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    if args.stress:
        stress(args.out)
    else:
        run(args.folder, args.out)
