"""Stress the protected initialization with controlled correspondence errors."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from identity_score import corr, hp, write
from transport_lab import SEEDS, byte, execute, geometry, remap
from transport_protect import graph
from transport_score import XY, gray, load, masks


def run(out, server):
    folder = out / "run"
    owner = geometry("reveal")[0]
    original = load(folder, "archive")
    noise = load(folder, "noise")[..., 0]
    rows = []
    for offset in (0, 2, 6):
        prefix = f"shift{offset}"
        # Keep the destination silhouette fixed and misregister the material only.
        uv = XY.copy()
        uv[:, :, 0] -= offset
        ok = (owner > 0) & (remap(owner, uv) == owner) & (uv[:, :, 0] >= 0)
        shifted = np.where(ok[..., None], remap(original, uv), original)
        mask = np.where(ok, remap(noise, uv), noise)
        if offset:
            cv.imwrite(str(folder / f"{prefix}.png"), byte(shifted))
            cv.imwrite(str(folder / f"{prefix}-noise.png"), byte(mask))
        for seed in SEEDS:
            if offset:
                w = graph(seed)
                for node in w.values():
                    args = node["inputs"]
                    if args.get("image") == "archive.png":
                        args["image"] = f"{prefix}.png"
                    if args.get("image") == "noise.png":
                        args["image"] = f"{prefix}-noise.png"
                    if node["class_type"] == "SaveImage":
                        args["filename_prefix"] = args["filename_prefix"].replace(
                            "transport/", f"transport/{prefix}-"
                        )
                (folder / f"{prefix}-{seed}.json").write_text(json.dumps(w, indent=2))
                if server:
                    execute(server, w, folder)
            name = f"{prefix}-" if offset else ""
            generated = load(folder, f"{name}protected-{seed}")
            ref = hp(gray(load(folder, "reveal-appearance")))
            for area, region in masks("reveal").items():
                rows.append(
                    {
                        "offset": offset,
                        "seed": seed,
                        "area": area,
                        "correlation": corr(ref[region], hp(gray(generated))[region]),
                    }
                )
    write(out / "offsets.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    run(args.out, args.server)
