"""G16. Two printed facets and a protruding object in physical stereo."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from identity_score import write
from physical_fusion import read, stereo
from PIL import Image
from s0 import export, nodes


def support(d):
    """Robust affine disparity with a continuous vertical fold."""
    y, x = np.indices(d.shape)
    valid = (d > 0) & (x % 3 == 0) & (y % 3 == 0)
    if valid.sum() < 100:
        raise ValueError("Insufficient disparity")
    z = d[valid]
    best = np.inf
    for hinge in range(d.shape[1] // 4, 3 * d.shape[1] // 4, 3):
        basis = np.stack([np.ones_like(x), x, y, np.abs(x - hinge)], axis=-1)
        a = basis[valid]
        w = np.ones(len(z))
        for _ in range(6):
            coef = np.linalg.lstsq(a * w[:, None], z * w, rcond=None)[0]
            err = abs(z - a @ coef)
            w = 1 / np.sqrt(1 + (err / 0.75) ** 2)
        loss = np.mean(np.minimum(err, 2))
        if loss < best:
            best = loss
            plane = basis @ coef
            fold = hinge
    return plane, fold


def run(root, out):
    node = nodes()
    # Fixed board interior. Exclude the floor and exterior background.
    roi = np.s_[12:314, 104:370]
    ds = []
    with ZipFile(root / "Monopoly.zip") as z:
        for light in (1, 2, 3):
            a, b = [read(z, "Monopoly", i, light) for i in (1, 5)]
            ds.append(
                stereo(*(cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in (a, b)))[roi]
            )
            Image.fromarray(a[roi][:, :, ::-1]).save(out / f"board-{light}.png")
        truth = (
            cv.imdecode(np.frombuffer(z.read("Monopoly/disp1.png"), np.uint8), 0)[roi]
            / 3
        )
    # Independent scoring reference from structured light only.
    ref, _ = support(truth)
    raised = (truth - ref) > 3
    flat = (truth > 0) & (abs(truth - ref) < 1)
    rows = []
    stack = np.stack(ds)
    pooled = np.median(stack, axis=0)
    for arm, d in zip(("first", "second", "third", "median"), [*ds, pooled]):
        plane, hinge = support(d)
        exception = d - plane > 3
        corrected = np.where(exception, d, plane)
        for kind, pred in [("raw", d), ("local", corrected)]:
            ok = (truth > 0) & (pred > 0)
            rows.append(
                {
                    "light": arm,
                    "mode": kind,
                    "fold": hinge + 104,
                    "coverage": ok.sum() / (truth > 0).sum(),
                    "common_mae": np.mean(
                        abs(pred[(truth > 0) & (d > 0)] - truth[(truth > 0) & (d > 0)])
                    ),
                    "mae": np.mean(abs(pred[ok] - truth[ok])),
                    "raised": int(raised.sum()),
                    "hit": int((exception & raised).sum()),
                    "flat": int(flat.sum()),
                    "extra": int((exception & flat).sum()),
                    "board_mae": np.mean(abs(pred[flat & ok] - truth[flat & ok])),
                }
            )
        Image.fromarray(exception.astype("uint8") * 255).save(
            out / f"board-{arm}-mask.png"
        )
        export(
            node, out / f"board-{arm}", np.clip((40 - corrected) / 16, 0, 1).astype("f")
        )
    Image.fromarray(raised.astype("uint8") * 255).save(out / "board-reference.png")
    write(out / "board.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.root, a.out)
