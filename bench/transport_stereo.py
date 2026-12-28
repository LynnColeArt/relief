"""Real viewpoint changes with estimated disparity. Reference depths score only."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from identity_score import PROMPTS, corr, hp, write
from physical_fusion import stereo


def sample(a, x):
    y = np.indices(x.shape, dtype="f")[0]
    return cv.remap(a, x, y, cv.INTER_LINEAR)


def run(data, out):
    rows = []
    for scene in PROMPTS:
        with ZipFile(data / f"{scene}.zip") as z:

            def read(name, z=z, scene=scene):
                raw = z.read(f"{scene}/{name}.png")
                return cv.imdecode(np.frombuffer(raw, np.uint8), 0)

            left, right = [read(f"Illum1/Exp2/view{i}") for i in (1, 5)]
            dl, dr = [read(f"disp{i}").astype("f") / 3 for i in (1, 5)]
        x = np.indices(left.shape, dtype="f")[1]
        forward = stereo(left, right)
        back = stereo(right[:, ::-1].copy(), left[:, ::-1].copy())[:, ::-1]
        src = x + back
        inverse = sample(forward, src)
        valid = (back >= 0) & (src < left.shape[1] - 1)
        mutual = valid & (inverse >= 0) & (abs(back - inverse) < 1)
        # Reject matches near disparity breaks and poorly reproduced patches.
        kernel = np.ones((5, 5), "uint8")
        spread = cv.dilate(back, kernel) - cv.erode(back, kernel)
        mismatch = cv.blur(abs(sample(left.astype("f"), src) - right), (5, 5))
        strict = mutual & (spread < 2) & (mismatch < 12)
        # Score inside the common matching domain. Exclude ambiguous or invalid GT.
        expected = x + dr
        dl_at = sample(dl, expected)
        mask = (dr > 0) & (dl_at > 0) & (expected >= 96) & (x < left.shape[1] - 96)
        shared = mask & (abs(dl_at - dr) <= 1)
        hidden = mask & (dl_at - dr >= 3)
        detail = hp(left.astype("f") / 255)
        target = hp(right.astype("f") / 255)
        for method, ok in [
            ("direct", valid),
            ("reciprocal", mutual),
            ("strict", strict),
        ]:
            overlap = shared & ok
            rows.append(
                {
                    "scene": scene,
                    "method": method,
                    "shared": shared.sum(),
                    "hidden": hidden.sum(),
                    "coverage": overlap.sum() / shared.sum(),
                    "within1": (abs(back - dr)[overlap] <= 1).mean(),
                    "false_accept": ok[hidden].mean(),
                    "fixed": corr(detail[overlap], target[overlap]),
                    "warped": corr(sample(detail, src)[overlap], target[overlap]),
                }
            )
    write(out / "stereo.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.data, args.out)
