"""Paired directional relighting and albedo stress test of the B3 path."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from bands import evaluate, score
from boundary import linear
from joint import write_table
from multiscale_heads import project, refine
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter


def observations(truth, mask, validation=False):
    indices = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    q, p = np.gradient(gaussian_filter(truth[tuple(indices)], 1) * (len(mask) - 1))
    y, x = np.indices(mask.shape)
    # Identical geometry and lighting in each pair. Change only reflectance.
    pattern = 1 + 0.15 * np.sin(2 * np.pi * (x + 0.5 * y) / 12)
    if validation:
        pattern = 1 + 0.12 * np.sin(2 * np.pi * (0.35 * x - y) / 17 + 0.8)
    slant = 0.55 if validation else 0.7
    for angle in (35, 215) if validation else (0, 90, 180, 270):
        a = np.radians(angle)
        diffuse = (1 - slant * (p * np.cos(a) + q * np.sin(a))) / np.sqrt(
            (1 + slant**2) * (1 + p * p + q * q)
        )
        shade = 0.2 + 0.7 * np.maximum(0, diffuse)
        for painted in (False, True):
            intensity = shade * pattern if painted else shade
            color = intensity[..., None] * np.array([0.8, 0.59, 0.46])
            color[~mask] = 0.08
            im = Image.fromarray(np.rint(255 * color).clip(0, 255).astype(np.uint8))
            yield angle, painted, im


def stress(job):
    root, key = job
    truth, mask, _, _ = project(root, key)
    rows = []
    for angle, painted, im in observations(truth, mask):
        maps, stats = evaluate(im, True)
        # Diagnostic only. Keep B3 unchanged. Supply the renderer
        # silhouette solely to the last refinement pass.
        maps["oracle"], oracle = refine(
            linear[np.asarray(im)],
            maps["base"],
            mask.astype(np.float32),
            3,
            bands="separated",
        )
        rows.append(
            dict(
                score(key, root, maps, stats),
                angle=angle,
                painted=int(painted),
                oracle_used=int(oracle[3]),
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "heads", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    with args.heads.open() as f:
        jobs = [
            (args.root, r["key"]) for r in csv.DictReader(f) if r["key"].endswith("v00")
        ]
    with ProcessPoolExecutor(6) as pool:
        write_table(
            args.out, (row for group in pool.map(stress, jobs) for row in group)
        )
