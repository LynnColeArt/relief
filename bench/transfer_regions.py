"""Descriptive patches chosen on the four 512 px controls. No fit uses these."""

import sys
from pathlib import Path

import numpy as np
from identity_score import write
from PIL import Image
from transfer_maps import bands

REGIONS = {
    "apples": {
        "grass": (15, 20, 96, 130),
        "fruit": (147, 162, 364, 241),
        "weave": (137, 310, 374, 365),
    },
    "bust": {
        "hair": (145, 93, 257, 133),
        "face": (145, 145, 228, 222),
        "shadow": (53, 438, 144, 460),
    },
    "library": {
        "shelves": (6, 120, 44, 294),
        "vault": (204, 38, 308, 174),
        "floor": (190, 350, 336, 382),
    },
    "field": {
        "corn": (61, 270, 477, 313),
        "sky": (52, 18, 410, 70),
        "mountains": (184, 210, 393, 245),
    },
}


def measure(folder, arms=("base", "adaptive", "uniform"), report="regions.csv"):
    rows = []
    for scene, patches in REGIONS.items():
        for arm in arms:
            with Image.open(folder / f"{scene}-{arm}.png") as im:
                z = np.asarray(im, dtype=float)
            fine = bands(z)[-1]
            for label, (x, y, u, v) in patches.items():
                rows.append(
                    {
                        "scene": scene,
                        "patch": label,
                        "arm": arm,
                        "fine_rms_levels": np.sqrt(np.mean(fine[y:v, x:u] ** 2)),
                    }
                )
    write(folder / report, rows)


if __name__ == "__main__":
    measure(Path(sys.argv[1]))
