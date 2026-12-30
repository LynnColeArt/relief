"""Score paired controls and export the conservative fallback policy."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile

import numpy as np
from channel_checks import EXTRA, RIDGE_X, RIDGE_Y, TEST
from channel_lab import ARMS
from chroma_lab import rgb
from diffusion_score import gray, score, smooth
from fixed_diffusion import SEEDS, execute
from geometry_diffusion import SCENES, build
from identity_score import write
from ownership_votes import LUMA
from PIL import Image


def active_scenes(out):
    with (out / "channels.csv").open() as f:
        active = {r["scene"] for r in csv.DictReader(f) if int(r["traces"])}
    return active


def skyline(sample):
    # Measure green incursions well above the skyline and the position of
    # a falling luminance step around independently marked ridge points.
    r, g, b = sample[:180].transpose(2, 0, 1)
    green = ((g > r + 0.04) & (g > b + 0.04)).mean()
    y = smooth(sample @ LUMA, 3)
    x = np.arange(y.shape[1])
    ridge = np.interp(x, RIDGE_X, RIDGE_Y).round().astype(int)
    drop = y[ridge - 7, x] - y[ridge + 7, x]
    return {"green": green, "ridge_support": (drop > 0.08).mean()}


def report(previous, out, active):
    rows = []
    for scene in SCENES:
        source = gray(out / f"{scene}-source.png")
        for seed in SEEDS + EXTRA:
            if seed in EXTRA and scene not in ("apples", "field"):
                continue
            arms = TEST if seed in EXTRA else ("oriented", "orientedcolor", *ARMS)
            if scene == "field":
                arms = (*arms, "retained")
            for arm in arms:
                path = previous if arm.startswith("oriented") and seed in SEEDS else out
                file = path / f"{scene}-{arm}-{seed}.png"
                with Image.open(file) as im:
                    sample = (
                        np.asarray(
                            im.convert("L").resize(source.shape[::-1]), dtype="f"
                        )
                        / 255
                    )
                chosen = arm in (
                    ("layers", "retained")
                    if scene in active
                    else ("oriented", "orientedcolor")
                )
                if chosen:
                    suffix = (
                        "color" if arm.endswith("color") or arm == "retained" else ""
                    )
                    control = path / f"{scene}-{arm}.png"
                    chosen_control = out / f"{scene}-selected{suffix}.png"
                    np.testing.assert_array_equal(rgb(control), rgb(chosen_control))
                    copyfile(file, out / f"{scene}-selected{suffix}-{seed}.png")
                row = dict(
                    scene=scene,
                    seed=seed,
                    arm=arm,
                    selected=int(chosen),
                    **score(source, sample),
                    green="",
                    ridge_support="",
                )
                if scene == "field":
                    row.update(skyline(rgb(file, source.shape[::-1])))
                rows.append(row)
    write(out / "paired.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--replay")
    a = p.parse_args()
    active = active_scenes(a.out)
    if a.replay:
        image = gray(a.out / "apples-source.png")
        execute(
            a.replay,
            build("apples", 6019, *image.shape[::-1], ("selectedcolor",)),
            a.out,
        )
        print(
            "Replay max change in levels",
            255
            * abs(
                rgb(a.out / "apples-selectedcolor-6019.png")
                - rgb(a.previous / "apples-orientedcolor-6019.png")
            ).max(),
        )
    else:
        report(a.previous, a.out, active)
