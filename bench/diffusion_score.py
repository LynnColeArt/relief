"""Source-aligned edges and detail under paired noise. All scoring uses pixels only."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np
from fixed_diffusion import CONTROLS, PROMPTS, SEEDS
from PIL import Image, ImageDraw, ImageFont

LABELS = [
    "Prompt only",
    "Natural",
    "Geometry",
    "Split mono",
    "Split spectral",
    "Matched mono",
    "Matched spectral",
    "Scene mono",
    "Scene spectral",
]


def gray(p):
    return cv.imread(str(p), cv.IMREAD_GRAYSCALE).astype("f") / 255


def smooth(a, sigma):
    return cv.GaussianBlur(a, (0, 0), sigma)


def gradients(a, sigma):
    y, x = np.gradient(smooth(a, sigma))
    return np.hypot(x, y), np.arctan2(y, x) % np.pi


def alignment(a, b, sigma, tolerance, region):
    """Bidirectional fraction of strong edges with nearby compatible orientation."""

    def edges(im):
        strength, angle = gradients(im, sigma)
        keep = (strength > np.quantile(strength[region], 0.90)) & region
        return keep, np.rint(8 * angle / np.pi).astype("i") % 8

    def fraction(source, target):
        m, d = source
        n, e = target
        found = 0
        for k in range(8):
            eligible = n & (((e - k + 1) % 8) <= 2)
            dist = cv.distanceTransform((~eligible).astype("uint8"), cv.DIST_L2, 5)
            found += np.count_nonzero(m & (d == k) & (dist <= tolerance))
        return found / max(m.sum(), 1)

    x, y = edges(a), edges(b)
    p, r = fraction(x, y), fraction(y, x)
    return 2 * p * r / max(p + r, 1e-10)


def score(a, b):
    inside = np.zeros_like(a, bool)
    inside[12:-12, 12:-12] = True
    # Exclude strong source boundaries from the fine-detail evaluation.
    strength, _ = gradients(a, 5)
    fine = inside & (strength < np.quantile(strength[inside], 0.7))

    def texture(im):
        hp = im - smooth(im, 2)
        return np.log(0.003 + np.sqrt(np.maximum(0, smooth(hp**2, 6))))

    def corr(x, y):
        u, v = x - x.mean(), y - y.mean()
        return float((u * v).mean() / max(1e-12, u.std() * v.std()))

    return {
        "layout": alignment(a, b, 5, 8, inside),
        "fine": alignment(a, b, 0.9, 2, fine),
        "texture": corr(texture(a)[fine], texture(b)[fine]),
        "signed": corr((a - smooth(a, 2))[fine], (b - smooth(b, 2))[fine]),
    }


def grid(folder, out, seed, compact=False, crop=False):
    arms = ["source", *CONTROLS]
    labels = ["Original", *LABELS]
    if compact:
        indices = [0, 4, 5, 6, 7]
        arms = [arms[i] for i in indices]
        labels = [labels[i] for i in indices]
    w, h = 210, 240
    sheet = Image.new("RGB", (len(arms) * (w + 10) + 10, 4 * (h + 38) + 60), "#10202f")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    for j, label in enumerate(labels):
        d.text((12 + j * (w + 10), 16), label, font=font, fill="#ffffff")
    for i, scene in enumerate(PROMPTS):
        y = 68 + i * (h + 38)
        caption = f"{scene}    /    seed {seed}" if seed else scene
        d.text((12, y - 24), caption, font=font, fill="#ffcc81")
        for j, arm in enumerate(arms):
            path = folder / (
                f"{scene}-source.png" if not j else f"{scene}-{arm}-{seed or 'map'}.png"
            )
            with Image.open(path) as im:
                if crop:
                    im = im.crop((119, 136, 329, 376))
                sheet.paste(
                    im.resize((w, h), Image.Resampling.LANCZOS),
                    (10 + j * (w + 10), y),
                )
    name = "detail" if crop else "paired" if compact else "grid"
    filename = f"{name}-{seed}.jpg" if seed else "controls.jpg"
    sheet.save(out / filename, quality=94)


def run(folder, out):
    rows = []
    for scene in PROMPTS:
        source = gray(folder / f"{scene}-source.png")
        for seed in SEEDS:
            for arm in CONTROLS:
                p = folder / f"{scene}-{arm}-{seed}.png"
                if not p.exists():
                    raise FileNotFoundError(p)
                rows.append(
                    dict(scene=scene, seed=seed, arm=arm, **score(source, gray(p)))
                )
    if rows:
        with (out / "scores.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for arm in CONTROLS:
        subset = [r for r in rows if r["arm"] == arm]
        if subset:
            print(
                arm,
                len(subset),
                *[
                    round(np.mean([r[key] for r in subset]), 4)
                    for key in ["layout", "fine", "texture", "signed"]
                ],
            )
    grid(folder, out, None, True)
    for seed in SEEDS:
        grid(folder, out, seed)
        grid(folder, out, seed, True)
        grid(folder, out, seed, True, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.folder, args.output)
