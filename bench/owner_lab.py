"""G6 and G8. Match two sides across segmentations and test signed depth."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_lab import signed
from geometry_fit import reconstruct
from geometry_lab import PHOTOS
from identity_score import write
from junction_audit import stage
from ownership_votes import pair_votes, sides, signed_gate
from persistent_edges import restore, support
from PIL import Image
from s0 import export, nodes, score
from s0_fixtures import cases
from s2 import inputs


def scenes(folder):
    for name in PHOTOS:
        with Image.open(folder / f"{name}.png") as im:
            yield name, None, np.asarray(im.convert("RGB"))
    for name, f, source, _ in inputs():
        yield name, f, source


def run(folder, out):
    node = nodes()
    out.mkdir(parents=True, exist_ok=True)
    core = dict(cases())
    metrics = []
    matches = []
    for name, f, source in scenes(folder):
        image = torch.from_numpy(source.astype("f") / 255)[None]
        levels = {s: stage(node, image[0], s) for s in (256, 384, 512)}
        rgb, maps, _ = reconstruct(node, source, image, levels)
        base, surface = maps["single"], maps["surface"]
        spatial = support(levels)
        pairs = pair_votes(levels)
        patches = pair_votes(levels, local=True)
        arms = {
            "patch": patches,
            "patch_signed": signed_gate(patches, surface, base),
            "spatial": spatial,
            "owners": pairs,
            "signed": signed_gate(pairs, surface, base),
            "veto": signed_gate(spatial, surface, base),
        }
        if f is None or name in core:
            Image.fromarray(rgb).save(out / f"{name}-source.png")
        for arm, votes in arms.items():
            z = restore(base, surface, votes, limit=0.035).clip(0, 1)
            if f is None or name in core:
                export(
                    node, out / f"{name}-{arm}", np.ascontiguousarray(1 - z, dtype="f")
                )
            if f is not None:
                metrics.append(
                    dict(
                        scene=name,
                        group="core" if name in core else "stress",
                        arm=arm,
                        probes=len(f.probes),
                        **score(f, 1 - z),
                        **signed(1 - f.distance, z),
                    )
                )
            total = correct = 0
            mask = np.zeros(base.shape, np.uint8)
            for axis, count in enumerate(votes):
                keep = (count >= 2) & (abs(np.diff(surface, axis=axis)) > 0.08)
                total += keep.sum()
                mask.swapaxes(0, axis)[:-1] |= keep.swapaxes(0, axis)
                if f is not None:
                    a, b = sides(f.ids, axis, 2)
                    left, right = sides(f.ids, axis, 0)
                    correct += (keep & (a != b) & (a == left) & (b == right)).sum()
            matches.append(
                {
                    "scene": name,
                    "arm": arm,
                    "jumps": total,
                    "exact_pair": correct if f is not None else "",
                }
            )
            if f is None or name in core:
                Image.fromarray(mask * 255).save(out / f"{name}-{arm}-cuts.png")
        print(name, flush=True)
    write(out / "orders.csv", metrics)
    write(out / "owners.csv", matches)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.folder, args.out)
