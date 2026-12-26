"""Post hoc pixel audit. Truth is only used after all candidate maps exist."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from boundary import linear
from correspondence import transfer
from joint import bridge, joint, write_table
from multiscale_heads import project
from PIL import Image
from portrait.volume import solve as portrait


def audit(job):
    root, key = job
    with Image.open(
        root / "data/flame-comfy-dns-1000-v2" / (key + "-source.png")
    ) as im:
        prior = portrait(bridge(), im)[0]
        rgb = linear[np.asarray(im.convert("RGB"))]
    ids, _, fit, *_ = joint(rgb, prior, 0.25, passes=4)
    maps, _ = transfer(rgb, prior, ids, fit)
    local = maps["local_"]
    linked = maps["linked_"]
    gate = joint(rgb, prior, 0.25, passes=4, structural="gate")[2]
    truth, mask, _, _ = project(root, key)
    # Freeze an affine calibration from local to renderer nearness for
    # all three methods. Avoid assigning physical units to raw output.
    x = local[mask].astype(float)
    y = truth[mask]
    scale = np.mean((x - x.mean()) * (y - y.mean())) / x.var()
    offset = y.mean() - scale * x.mean()
    row = {"key": key}
    active = abs(gate - local) > 1e-6
    for group, subset in (
        ("kept", active),
        ("suppressed", ~active & (abs(linked - local) > 1e-6)),
    ):
        take = mask & subset
        row[group + "_pixels"] = int(take.sum())
        for name, z in (("local", local), ("linked", linked), ("gate", gate)):
            err = abs(scale * z[take].astype(float) + offset - truth[take])
            row[group + "_" + name] = err.mean() if err.size else ""
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("heads", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.heads.open() as f:
        jobs = [(args.root, row["key"]) for row in csv.DictReader(f)]
    with ProcessPoolExecutor(6) as pool:
        write_table(args.out, pool.map(audit, jobs))
