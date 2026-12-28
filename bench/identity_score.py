"""Measure spatial fidelity, localized marking contrast and silhouette support."""

import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from diffusion_score import gray, score
from identity_lab import ARMS, PROMPTS, SEEDS, blur
from PIL import Image, ImageDraw, ImageFont

# Source-only rectangles and landmarks in the fixed 448 x 512 framing.
# Wallpaper, mineral deposit, handwritten stone label, printed animal.
PATCH = {
    "Aloe": (10, 30, 116, 216),
    "Flowerpots": (300, 110, 418, 208),
    "Rocks2": (290, 421, 353, 475),
    "Cloth3": (30, 211, 116, 299),
}
# Local outlines at rim endpoints, overlaps and silhouette turns.
LANDMARKS = {
    "Aloe": [
        (132, 18),
        (235, 68),
        (317, 56),
        (196, 412),
        (350, 380),
        (214, 492),
        (320, 491),
        (247, 366),
    ],
    "Flowerpots": [
        (44, 97),
        (170, 77),
        (225, 251),
        (10, 303),
        (244, 299),
        (292, 105),
        (340, 308),
        (112, 447),
    ],
    "Rocks2": [
        (80, 32),
        (216, 87),
        (54, 95),
        (307, 96),
        (310, 209),
        (246, 249),
        (150, 209),
        (380, 369),
    ],
    "Cloth3": [
        (30, 220),
        (94, 170),
        (217, 224),
        (278, 105),
        (252, 192),
        (270, 338),
        (310, 426),
        (379, 404),
    ],
}


def hp(x):
    return x - blur(x, 3)


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float(np.mean(x * y) / max(1e-9, x.std() * y.std()))


def landmarks(a, b, scene):
    def edges(x):
        gy, gx = np.gradient(blur(x, 2.5))
        mag = np.hypot(gy, gx)
        return mag, np.arctan2(gy, gx)

    ma, aa = edges(a)
    mb, ab = edges(b)
    yy, xx = np.mgrid[-6:7, -6:7]
    offsets = np.stack([yy, xx], -1)[xx**2 + yy**2 <= 36]
    # Each point votes once if half its local strong source edges survive.
    hits = []
    for x, y in LANDMARKS[scene]:
        left, top = max(0, x - 14), max(0, y - 14)
        patch = ma[top : y + 15, left : x + 15]
        v, u = np.where(patch > np.quantile(patch, 0.85))
        v, u = v + top, u + left
        j = v[:, None] + offsets[:, 0]
        i = u[:, None] + offsets[:, 1]
        keep = (j >= 0) & (j < a.shape[0]) & (i >= 0) & (i < a.shape[1])
        i = i.clip(0, a.shape[1] - 1)
        j = j.clip(0, a.shape[0] - 1)
        match = (np.abs(np.cos(aa[v, u, None] - ab[j, i])) > 0.866) & (
            mb[j, i] > 0.45 * ma[v, u, None]
        )
        hits.append(float((keep & match).any(axis=1).mean()))
    return np.array(hits)


def patch(scene):
    x, y, r, b = PATCH[scene]
    return np.s_[y:b, x:r]


def geometry(folder, data, out):
    rows = []
    for scene in PROMPTS:
        with ZipFile(data / f"{scene}.zip") as z:
            gt = cv.imdecode(np.frombuffer(z.read(f"{scene}/disp1.png"), np.uint8), 0)[
                :, 96:
            ]
        gt = cv.resize(gt.astype("f") / 3, (448, 512), interpolation=cv.INTER_NEAREST)
        valid = cv.erode((gt > 0).astype("uint8"), np.ones((17, 17), "uint8")).astype(
            bool
        )
        low = cv.erode(gt, np.ones((11, 11), "uint8"))
        high = cv.dilate(gt, np.ones((11, 11), "uint8"))
        smooth = valid & ((high - low) <= 1)
        jumps = valid & ((high - low) >= 4)
        for arm in ("full", "broad", "gated"):
            field = gray(folder / f"{scene}-{arm}.png")

            def rms(x):
                return float(np.sqrt(np.mean(x * x)))

            residual = hp(field)
            rows.append(
                {
                    "scene": scene,
                    "arm": arm,
                    "mark": rms(residual[patch(scene)]),
                    "smooth": rms(residual[smooth]),
                    "jump": rms(residual[jumps]),
                    "smooth_n": smooth.sum(),
                    "jump_n": jumps.sum(),
                }
            )
    write(out / "geometry.csv", rows)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def metrics(folder, out):
    rows = []
    for scene in PROMPTS:
        a = gray(folder / f"{scene}-source.png")
        roi = patch(scene)
        assert np.array_equal(
            gray(folder / f"{scene}-decoded.png"), gray(folder / f"{scene}-full.png")
        )
        for seed in SEEDS:
            for arm in ARMS:
                path = folder / f"{scene}-{arm}-{seed}.png"
                b = gray(path)
                if arm == "decoded":
                    assert np.array_equal(
                        cv.imread(str(path)),
                        cv.imread(str(folder / f"{scene}-full-{seed}.png")),
                    )
                points = landmarks(a, b, scene)
                rows.append(
                    dict(
                        scene=scene,
                        seed=seed,
                        arm=arm,
                        **score(a, b),
                        mark=corr(hp(a)[roi], hp(b)[roi]),
                        hits=int((points >= 0.5).sum()),
                        **{f"p{i}": v for i, v in enumerate(points)},
                    )
                )
    write(out / "scores.csv", rows)
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        print(
            arm,
            *[
                round(float(np.mean([r[k] for r in group])), 4)
                for k in ("layout", "fine", "signed", "mark", "hits")
            ],
        )


def sheet(folder, out, arms, seed, zoom=False):
    w, h = (204, 204) if zoom else (196, 224)
    page = Image.new("RGB", ((w + 8) * len(arms) + 8, 4 * (h + 27) + 42), "#132537")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    for j, (arm, title) in enumerate(arms.items()):
        x = 8 + (w + 8) * j
        draw.text((x, 7), title, font=font, fill="white")
        for i, scene in enumerate(PROMPTS):
            y = 58 + i * (h + 27)
            if j == 0:
                draw.text(
                    (x, y - 23), f"{scene}   /   {seed}", font=font, fill="#ffcc81"
                )
            suffix = arm if arm == "source" or seed == "maps" else f"{arm}-{seed}"
            with Image.open(folder / f"{scene}-{suffix}.png") as im:
                if zoom:
                    l, t, r, b = PATCH[scene]
                    side = max(b - t, r - l)
                    left = max(0, min((l + r - side) // 2, im.width - side))
                    top = max(0, min((t + b - side) // 2, im.height - side))
                    im = im.crop((left, top, left + side, top + side))
                page.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x, y))
    page.save(out, quality=95)


def annotations(folder, out):
    page = Image.new("RGB", (448 * 2, 512 * 2))
    for i, scene in enumerate(PROMPTS):
        with Image.open(folder / f"{scene}-source.png") as im:
            draw = ImageDraw.Draw(im)
            draw.rectangle(PATCH[scene], outline="#ffde57", width=3)
            for j, (x, y) in enumerate(LANDMARKS[scene]):
                draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline="#07f5ff", width=3)
                draw.text(
                    (x + 6, y + 4),
                    str(j),
                    fill="white",
                    stroke_width=2,
                    stroke_fill="black",
                )
            page.paste(im, (i % 2 * 448, i // 2 * 512))
    page.save(out / "annotations.jpg", quality=96)


def pots(folder, out):
    columns = ["source", "full", "spectral", "gated", "appearance", "raw", "ungated"]
    page = Image.new("RGB", (len(columns) * 172, 3 * 192 + 30), "#132537")
    draw = ImageDraw.Draw(page)
    for j, arm in enumerate(columns):
        draw.text((j * 172 + 4, 4), arm, font=ImageFont.truetype("DejaVuSans.ttf", 16))
        for i, seed in enumerate(SEEDS):
            path = (
                "Flowerpots-source.png"
                if arm == "source"
                else f"Flowerpots-{arm}-{seed}.png"
            )
            with Image.open(folder / path) as im:
                page.paste(
                    im.resize((168, 192), Image.Resampling.LANCZOS),
                    (j * 172, 30 + i * 192),
                )
    page.save(out / "pots.jpg", quality=95)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path)
    args = p.parse_args()
    out = args.out
    folder = out / "run"
    annotations(folder, out)
    pots(folder, out)
    if args.data:
        geometry(folder, args.data, out)
    sheet(
        folder,
        out / "maps.jpg",
        {
            "source": "Source",
            "full": "Full depth",
            "evidence": "Light variation",
            "gated": "Filtered depth",
            "base": "Blurred start",
            "appearance": "Appearance start",
        },
        "maps",
    )
    for seed in SEEDS:
        arms = {
            "source": "Source",
            "full": "Full depth",
            "gated": "Filtered depth",
            "base": "Blurred start",
            "appearance": "Separate markings",
            "raw": "Original start",
        }
        sheet(folder, out / f"identity-{seed}.jpg", arms, seed)
        sheet(folder, out / f"markings-{seed}.jpg", arms, seed, True)
        sheet(
            folder,
            out / f"composition-{seed}.jpg",
            {
                "source": "Source",
                "full": "Full",
                "broad": "Less detail",
                "detail": "Less broad",
                "weak": "Both reduced",
                "spectral": "Spectral",
                "decoded": "Decoded",
                "ungated": "Marks + full depth",
            },
            seed,
        )
    metrics(folder, out)
