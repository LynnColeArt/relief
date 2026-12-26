"""Private review sheets with fixed depth and detail scales across methods."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from bands import evaluate
from boundary import linear
from joint import bridge, joint
from multiscale_heads import refine
from PIL import ImageOps
from references import read
from scene import solve
from scipy.ndimage import gaussian_filter


def render(root, rows, folder, portrait):
    fig, axes = plt.subplots(
        len(rows), 6, figsize=(14, 2.45 * len(rows) + 1.5), squeeze=False
    )
    fig.subplots_adjust(
        left=0.02, right=0.98, top=0.88, bottom=0.09, wspace=0.035, hspace=0.18
    )
    title = (
        "Portraits • estimated mask"
        if portrait
        else "Objects and streets • full-frame mask"
    )
    fig.text(0.02, 0.943, title, weight="bold", fontsize=17, color="#192d44")
    for j, row in enumerate(rows):
        with read(root / row["name"]) as source:
            source.thumbnail((512, 512))
            im = ImageOps.exif_transpose(source).convert("RGB")
        if portrait:
            maps, stats = evaluate(im, True)
        else:
            rgb = linear[np.asarray(im)]
            prior = solve(bridge(), rgb, 0.65)[0]
            z = joint(rgb, prior, 0.25, passes=4)[2]
            maps = {"base": z}
            for method in ("original", "separated"):
                maps[method], stats = refine(rgb, z, np.ones_like(z), 3, bands=method)

        def hp(v):
            return gaussian_filter(v, 2) - v

        for k, ax in enumerate(axes[j]):
            ax.axis("off")
            if j == 0:
                ax.set_title(
                    [
                        "Input",
                        "B3",
                        "Original",
                        "Separated",
                        "Original detail",
                        "Separated detail",
                    ][k],
                    size=11,
                )
            if k == 0:
                ax.imshow(im)
                ax.text(
                    0,
                    -0.08,
                    row["pair"] + ("  •  fallback" if not stats[3] else ""),
                    transform=ax.transAxes,
                    fontsize=8,
                )
            elif k <= 3:
                ax.imshow(
                    1 - maps[("base", "original", "separated")[k - 1]],
                    vmin=0,
                    vmax=1,
                    cmap="gray",
                )
            else:
                ax.imshow(
                    hp(maps[("original", "separated")[k - 4]]),
                    vmin=-0.0015,
                    vmax=0.0015,
                    cmap="RdBu_r",
                )
        print(row["pair"], stats)
    fig.text(
        0.02,
        0.025,
        "Near is white. Detail is the signed deviation from a 2 px Gaussian blur, clipped at ±0.0015 normalized depth. Fallback retains B3.",
        size=10,
    )
    fig.savefig(folder / ("portraits.png" if portrait else "scenes.png"), dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    root, manifest, folder = map(Path, sys.argv[1:])
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    render(root, rows[:3], folder, True)
    render(root, rows[3:], folder, False)
