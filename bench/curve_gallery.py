"""Display the first eligible pair per scene and summarize held-out predictions."""

import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from cast_lab import overlap
from curve_photo import predict
from multi_shadow import cases
from PIL import Image, ImageDraw, ImageFont


def render(archive, out):
    with (out / "photo.csv").open() as f:
        rows = list(csv.DictReader(f))
    values = {
        (int(r["scene"]), int(r["object"]), r["mode"], r["model"]): float(r["iou"])
        for r in rows
    }
    ids = list(dict.fromkeys(k[0] for k in values))
    for mode, kind in [("true", "linear"), ("mirror", "curved"), ("hull", "curved")]:
        gains = np.array(
            [
                np.mean(
                    [
                        v - values[i, n, mode, kind]
                        for (i, n, m, k), v in values.items()
                        if i == idx and m == "true" and k == "curved"
                    ]
                )
                for idx in ids
            ]
        )
        boot = np.random.default_rng(231).choice(gains, (5000, len(gains))).mean(1)
        print(mode, kind, gains.mean(), np.percentile(boot, [2.5, 97.5]))
    page = Image.new("RGB", (1090, 1350), "#12202e")
    d = ImageDraw.Draw(page)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    for j, t in enumerate(
        ["SOBA photo", "Reference shadow", "Linear", "Quadratic", "Convex hull"]
    ):
        d.text((16 + j * 214, 12), t, font=font, fill="white")
    with ZipFile(archive) as z:
        for idx, gray, objects, shadows, _ in cases(z):
            if idx not in ids[:6]:
                continue
            n = next(k[1] for k in values if k[0] == idx)
            mask = objects[n]
            shadow = shadows[n]
            y0 = 48 + ids.index(idx) * 207
            x, y, w, h = cv.boundingRect(mask.astype("uint8"))
            yy, xx = np.indices(gray.shape)
            valid = ~objects.any(0)
            test = (yy // 6) % 2 == idx % 2
            foot = y + h - 1
            roi = valid & (abs(xx - x - w / 2) < 2.5 * h + w) & (abs(yy - foot) < 2 * h)
            hull = np.zeros_like(mask, dtype="uint8")
            cv.fillConvexPoly(
                hull, cv.convexHull(cv.findNonZero(mask.astype("uint8"))), 1
            )

            def fits(a, roi=roi, shadow=shadow, test=test, foot=foot, h=h):
                return [p for p, _, _ in predict(a, roi, shadow, test, foot, h)]

            for j, p in enumerate(
                [None, shadow, *fits(mask), fits(hull.astype(bool))[1]]
            ):
                a = np.repeat(gray[:, :, None], 3, 2)
                if j:
                    a = (a * 0.3).astype("uint8")
                    a[mask] = [133, 175, 213]
                    a[shadow & valid & ~test] = [145, 150, 158]
                    a[p & test & valid] = [255, 178, 68]
                u = 16 + 214 * j
                page.paste(Image.fromarray(a), (u, y0))
                if j != 1:
                    label = (
                        f"Scene {idx}"
                        if not j
                        else f"IoU  {overlap(p & test, shadow & valid & test):.2f}"
                    )
                    d.text((u, y0 + gray.shape[0]), label, font=font, fill="white")
            if idx == ids[5]:
                break
    d.text(
        (16, 1302),
        "Blue shows the caster. Gray bands provide the fit. Gold shows reference or predicted shadow on hidden bands.",
        font=font,
        fill="white",
    )
    d.text(
        (16, 1324),
        "SOBA v2 • Wang et al. • First eligible pair in each of six scenes • CC BY-NC-SA 2.0",
        font=font,
        fill="white",
    )
    page.save(out / "validation.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.archive, args.output)
