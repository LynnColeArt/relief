"""Compete camera outlines with extruded caster volumes on hidden SOBA bands."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from cast_lab import overlap, save
from curve_photo import predict
from multi_shadow import cases


def project_volume(mask, scale):
    # Give every occupied pixel a centered depth interval proportional
    # to its distance from the outline. Sweep its endpoints along the light.
    radius = cv.distanceTransform(mask.astype("uint8"), cv.DIST_L2, 5)
    y, x = np.where(mask)
    span = np.rint(scale * radius[y, x]).astype(int)
    delta = np.zeros((len(mask), mask.shape[1] + 1), dtype="i")
    np.add.at(delta, (y, np.maximum(0, x - span)), 1)
    np.add.at(delta, (y, np.minimum(mask.shape[1], x + span + 1)), -1)
    return delta.cumsum(1)[:, :-1] > 0


def run(path, out):
    rows = []
    with ZipFile(path) as z:
        for idx, gray, objects, shadows, _ in cases(z):
            valid = ~objects.any(0)
            yy, xx = np.indices(gray.shape)
            test = (yy // 6) % 2 == idx % 2
            for n, (m, shadow) in enumerate(zip(objects, shadows)):
                x, y, w, h = cv.boundingRect(m.astype("uint8"))
                foot = y + h - 1
                roi = (
                    valid
                    & (abs(xx - x - w / 2) < 2.5 * h + w)
                    & (abs(yy - foot) < 2 * h)
                )
                if (
                    min(w, h) < 12
                    or m.sum() < 200
                    or (shadow & valid).sum() < 80
                    or min((shadow & roi & test).sum(), (shadow & roi & ~test).sum())
                    < 25
                ):
                    continue
                hull = np.zeros_like(m, dtype="uint8")
                cv.fillConvexPoly(
                    hull, cv.convexHull(cv.findNonZero(m.astype("uint8"))), 1
                )
                group = []
                for mode, obj in [
                    ("camera", m),
                    ("hull", hull.astype(bool)),
                    ("thin", project_volume(m, 1.25)),
                    ("thick", project_volume(m, 2)),
                ]:
                    _, (pred, train, _) = predict(obj, roi, shadow, test, foot, h)
                    group.append(
                        {
                            "scene": idx,
                            "object": n,
                            "model": mode,
                            "train": train,
                            "iou": overlap(pred & test, shadow & test & valid),
                        }
                    )
                winner = max(group, key=lambda r: r["train"])
                for r in group:
                    rows.append({**r, "selected": int(r is winner)})
    save(out / "facing.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.archive, args.output)
