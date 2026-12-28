"""Score recursive outputs against hidden clean views and identical return poses."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from identity_score import corr, hp, write
from persistence import ARMS, TRACK
from PIL import Image, ImageDraw, ImageFont
from transport_lab import SEEDS, geometry, render, textures
from transport_score import gray, load, masks

MODES = (*ARMS, "estimated", "trust")
TITLES = [
    "Previous only",
    "Newest first",
    "Original, no mask",
    "Original + mask",
    "Estimated pose",
    "Confidence mask",
]
REVEALS = (2, 5, 7)


def marks(pose):
    areas = masks(pose)
    areas["surface"] = geometry(pose)[0] > 0
    return areas


def measure(out, source, seeds=SEEDS):
    folder = out / "run"
    material = textures(source)
    rows = []
    returns = []
    for t, pose in enumerate(TRACK[1:], 1):
        target, _ = render(pose, material)
        cv.imwrite(str(out / f"target-{t}.png"), target)
        truth = hp(gray(target.astype("f") / 255))
        regions = marks(pose)
        for seed in seeds:
            for mode in (*MODES, "enrolled") if t > 2 else MODES:
                key = f"{seed}-{t}-{mode}"
                final = load(folder, key)
                start = load(folder, key + "-input")
                observed = (
                    cv.imread(str(folder / (key + "-origin.png")), 0).astype("i") - 1
                )
                protection = 1 - load(folder, key + "-noise")[..., 0]
                delta = np.abs(final - start).mean(2)
                a, b = hp(gray(start)), hp(gray(final))
                for name, region in regions.items():
                    if region.sum() < 100:
                        continue
                    rows.append(
                        {
                            "frame": t,
                            "seed": seed,
                            "mode": mode,
                            "area": name,
                            "pixels": region.sum(),
                            "initial": (observed[region] == 0).mean(),
                            "generated": (observed[region] > 0).mean(),
                            "mask": protection[region].mean(),
                            "init_corr": corr(truth[region], a[region]),
                            "final_corr": corr(truth[region], b[region]),
                            "change": delta[region].mean(),
                        }
                    )
                if t == 7:
                    origin = "latest" if mode == "enrolled" else mode
                    earlier = hp(gray(load(folder, f"{seed}-2-{origin}")))
                    for name, region in regions.items():
                        returns.append(
                            {
                                "seed": seed,
                                "mode": mode,
                                "area": name,
                                "repeat": corr(earlier[region], b[region]),
                                "first": corr(truth[region], earlier[region]),
                                "last": corr(truth[region], b[region]),
                            }
                        )
    write(out / "scores.csv", rows)
    write(out / "return.csv", returns)
    for seed in seeds:
        gallery(out, seed)
        gallery(out, seed, True)
        enrollment(out, seed)


def gallery(out, seed, detail=False):
    w, h = (202, 146) if detail else (154, 176)
    frames = [2, 5, 7] if detail else list(range(1, 8))
    labels = (
        ["Initial", "Return 1", "Return 2", "Return 3"]
        if detail
        else [
            "First cover",
            "Reveal 1",
            "Number offscreen",
            "Second cover",
            "Reveal 2",
            "Third cover",
            "Reveal 3",
        ]
    )
    cols = len(labels)
    arms = (
        MODES if not detail else ("previous", "latest", "plain", "estimated", "trust")
    )
    page = Image.new("RGB", (162 + cols * (w + 6), 70 + len(arms) * (h + 7)), "#102333")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype("DejaVuSans.ttf", 14)
    draw.text(
        (10, 8),
        f"Seed {seed}   /   "
        + (
            "Printed face after each occlusion"
            if detail
            else "Seven successive generations"
        ),
        font=font,
        fill="#ffca79",
    )
    for j, title in enumerate(labels):
        draw.text((162 + j * (w + 6), 37), title, font=font)
    for i, mode in enumerate(arms):
        y = 62 + i * (h + 7)
        draw.text(
            (9, y + h // 2 - 10), TITLES[MODES.index(mode)], font=font, fill="#ffca79"
        )
        for j, t in enumerate(([0] if detail else []) + frames):
            with Image.open(
                out / "run" / ("initial.png" if not t else f"{seed}-{t}-{mode}.png")
            ) as im:
                if detail:
                    yy, xx = np.where(masks(TRACK[t])["face"])
                    cx, cy = round(xx.mean()), round(yy.mean())
                    im = im.crop((cx - 91, cy - 66, cx + 91, cy + 66))
                page.paste(
                    im.resize((w, h), Image.Resampling.LANCZOS), (162 + j * (w + 6), y)
                )
    page.save(out / f"{'face' if detail else 'sequence'}-{seed}.jpg", quality=96)


def enrollment(out, seed):
    page = Image.new("RGB", (1090, 665), "#112330")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    for col, (label, frame) in enumerate(
        [
            ("First generated reveal", f"{seed}-2-latest"),
            ("Newest first", f"{seed}-7-latest"),
            ("First reveal retained", f"{seed}-7-enrolled"),
            ("Original retained", f"{seed}-7-anchor"),
            ("Target", None),
        ]
    ):
        x = 10 + col * 216
        draw.text((x, 13), label, font=font, fill="white")
        with Image.open(
            out / "run" / f"{frame}.png" if frame else out / "target-7.png"
        ) as im:
            page.paste(im.resize((206, 236), Image.Resampling.LANCZOS), (x, 45))
            for i, (cx, cy) in enumerate([(166, 138), (89, 393)]):
                crop = im.crop((cx - 80, cy - 64, cx + 80, cy + 64))
                page.paste(
                    crop.resize((206, 165), Image.Resampling.LANCZOS),
                    (x, 292 + i * 175),
                )
    draw.text(
        (10, 641),
        f"Seed {seed}   /   First column at frame 2, remaining columns at frame 7",
        font=font,
        fill="#ffca79",
    )
    page.save(out / f"enrollment-{seed}.jpg", quality=97)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("source", type=Path)
    args = p.parse_args()
    measure(args.out, args.source)
