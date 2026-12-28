"""Measure distant ordering and spectral contrast independently of diffusion."""

import argparse
from pathlib import Path

import numpy as np
from identity_score import write
from PIL import Image
from s0 import cuts, dilate
from s0_fixtures import cases


def evaluate(folder):
    rows = []
    for name, f in cases():
        if name == "print":
            continue
        rng = np.random.default_rng(1701)
        y, x = np.indices(f.distance.shape)
        a, b = rng.integers(f.distance.size, size=(2, 50000))
        apart = np.hypot(x.flat[a] - x.flat[b], y.flat[a] - y.flat[b]) >= 32
        strong = f.distance.flat[b] - f.distance.flat[a] > 0.10
        keep = apart & strong
        a, b = a[keep], b[keep]
        for p in sorted(folder.glob(f"{name}-*-spectral.png")):
            arm = p.stem[len(name) + 1 : -len("-spectral")]
            with Image.open(folder / f"{name}-{arm}.png") as im:
                near = np.asarray(im, dtype="f") / 255
            with Image.open(p) as im:
                color = np.asarray(im, dtype="f") / 255
            diff = near.flat[a] - near.flat[b]
            edges = []
            inside = []
            for axis, mask in enumerate(cuts(f.distance)):
                contrast = np.linalg.norm(np.diff(color, axis=axis), axis=2)
                edges.append(contrast[mask])
                inside.append(contrast[~dilate(dilate(mask))])
            rows.append(
                {
                    "scene": name,
                    "arm": arm,
                    "pairs": len(a),
                    "correct": (diff > 0.02).mean(),
                    "reversed": (diff < -0.02).mean(),
                    "edge_rgb": np.concatenate(edges).mean(),
                    "interior_rgb": np.concatenate(inside).mean(),
                }
            )
    write(folder / "spectral.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    evaluate(parser.parse_args().folder)
