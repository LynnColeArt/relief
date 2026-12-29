"""G9. Hold the depth plane fixed and vary the RGB representation."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
from fixed_diffusion import SEEDS
from geometry_diffusion import SCENES, run
from identity_score import write
from ownership_votes import LUMA, encode
from PIL import Image

ARMS = ("mono", "spectral", "luma", "detail", "hybrid")


def prepare(source, folder):
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene in SCENES:
        for old, new in [
            ("source", "source"),
            ("bounded", "mono"),
            ("bounded-spectral", "spectral"),
        ]:
            copyfile(source / f"{scene}-{old}.png", folder / f"{scene}-{new}.png")
        with Image.open(folder / f"{scene}-mono.png") as im:
            d = np.array(im) / 255
        with Image.open(folder / f"{scene}-spectral.png") as im:
            c = np.array(im) / 255
        for name, a in encode(d, c).items():
            rgb = np.rint(255 * a).astype(np.uint8)
            Image.fromarray(rgb).save(folder / f"{scene}-{name}.png")
            rows.append(
                {
                    "scene": scene,
                    "arm": name,
                    "max_luma_error": abs(rgb @ LUMA - 255 * d).max(),
                }
            )
    write(folder / "luma.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    prepare(args.source, args.folder)
    run(args.folder, args.server, ARMS, seeds=SEEDS)
