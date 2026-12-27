"""Held-out shadow prediction on SOBA using known caster associations."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from cast_lab import overlap, save
from multi_shadow import cases, proposal


def predict(mask, valid, target, test, foot, height):
    # Inverse map from receiver to upright cutout. The same shadow rows
    # are hidden from every candidate, including when fitting light.
    y, x = np.where(valid)
    v = (foot - y).astype("f")
    train = ~test[y, x]
    truth = target[y, x] & train
    scores = []
    shears = np.linspace(-3, 3, 25, dtype="f")
    curvature = np.array([0, -0.85, 0.85, -0.4, 0.4], dtype="f")
    u = np.rint(
        x + shears[:, None, None] * v + curvature[None, :, None] * v**2 / height
    ).astype("i")
    ok = (u >= 0) & (u < mask.shape[1])
    u = np.clip(u, 0, mask.shape[1] - 1)
    scales = [-0.25, -0.5, -0.85, -1.3, -2, 0.25, 0.5, 0.85, 1.3, 2]
    for b in scales:
        rows = np.rint(foot - v / b).astype("i")
        pred = mask[rows.clip(0, foot), u] & ok & (rows >= 0) & (rows <= foot)
        hits = (pred & truth).sum(-1)
        scores.append(hits / np.maximum(1, (pred & train).sum(-1) + truth.sum() - hits))
    scores = np.array(scores)
    for k in [1, len(curvature)]:
        block = scores[:, :, :k]
        i, j, l = np.unravel_index(block.argmax(), block.shape)
        rows = np.rint(foot - v / scales[i]).astype("i")
        result = np.zeros_like(mask)
        result[y, x] = (
            mask[rows.clip(0, foot), u[j, l]] & ok[j, l] & (rows >= 0) & (rows <= foot)
        )
        yield result, block.max(), curvature[l]


def run(path, out):
    rows = []
    library = []
    with ZipFile(path) as z:
        for idx, gray, objects, shadows, _ in cases(z):
            valid = ~objects.any(0)
            dark = proposal(gray, objects)
            for n, (m, shadow) in enumerate(zip(objects, shadows)):
                x, y, w, h = cv.boundingRect(m.astype("uint8"))
                if min(w, h) < 12 or m.sum() < 200:
                    continue
                if len(library) < 72 and w >= 20 and h >= 20:
                    library.append(m[y : y + h, x : x + w])
                if (shadow & valid).sum() < 80:
                    continue
                foot = y + h - 1
                yy, xx = np.indices(m.shape)
                roi = (
                    valid
                    & (abs(xx - x - w / 2) < 2.5 * h + w)
                    & (abs(yy - foot) < 2 * h)
                )
                test = (yy // 6) % 2 == idx % 2
                if min((shadow & roi & test).sum(), (shadow & roi & ~test).sum()) < 25:
                    continue
                # Evaluate at every visible test pixel, including misses outside the ROI.
                flipped = m.copy()
                flipped[:, x : x + w] = m[:, x : x + w][:, ::-1]
                hull = np.zeros_like(m, dtype="uint8")
                cv.fillConvexPoly(
                    hull, cv.convexHull(cv.findNonZero(m.astype("uint8"))), 1
                )
                for mode, obj, target in [
                    ("true", m, shadow),
                    ("hull", hull.astype(bool), shadow),
                    ("mirror", flipped, shadow),
                    ("dark", m, dark),
                ]:
                    for kind, (pred, train, c) in zip(
                        ("linear", "curved"), predict(obj, roi, target, test, foot, h)
                    ):
                        rows.append(
                            {
                                "scene": idx,
                                "object": n,
                                "mode": mode,
                                "model": kind,
                                "train": train,
                                "curvature": c,
                                "iou": overlap(pred & test, shadow & test & valid),
                            }
                        )
    save(out / "photo.csv", rows)
    np.savez_compressed(out / "templates.npz", *library)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.archive, args.output)
