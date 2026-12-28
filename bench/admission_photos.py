"""Check lighting agreement on newly visible points of real stereo photographs."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from identity_score import PROMPTS, write
from surface_admission import Evidence, State
from transport_stereo import sample


def run(data, out):
    rows = []
    for scene in PROMPTS:
        with ZipFile(data / f"{scene}.zip") as z:

            def read(name, z=z, scene=scene):
                return cv.imdecode(
                    np.frombuffer(z.read(f"{scene}/{name}.png"), np.uint8),
                    cv.IMREAD_UNCHANGED,
                )

            dl, dr = [read(f"disp{i}").astype("f") / 3 for i in (1, 5)]
            photos = [
                read(f"Illum{i}/Exp2/view5")[..., :3].astype("f") / 255
                for i in (1, 2, 3)
            ]
        # The projected source point has larger disparity when hidden by a nearer owner.
        x = np.indices(dr.shape, dtype="f")[1]
        source = sample(dl, x + dr)
        new = (dr > 0) & (source - dr >= 3) & (x + dr < dr.shape[1] - 1)
        # A chromaticity comparison tolerates unknown per-light exposure.
        valid = [(rgb.max(2) < 0.98) & (rgb.mean(2) > 0.08) for rgb in photos]
        common = (
            (dr > 0)
            & (source > 0)
            & (abs(source - dr) <= 1)
            & np.logical_and.reduce(valid)
        )
        # Calibrate from shared surfaces only. The held light contributes no reveal pixels.
        medians = np.stack(
            [np.median(np.log(rgb[common] + 0.01), axis=0) for rgb in photos]
        )
        corrected = [
            np.maximum((rgb + 0.01) * np.exp(medians[0] - m) - 0.01, 0)
            for rgb, m in zip(photos, medians, strict=True)
        ]
        for mode, images in [("raw", photos), ("balanced", corrected)]:
            values = [rgb / (0.03 + rgb.sum(2, keepdims=True)) for rgb in images]
            for held in range(3):
                bank = Evidence(dr.shape, tolerance=0.04)
                for i in range(3):
                    if i != held:
                        bank.capture(values[i], valid[i], i, i)
                _, state = bank.resolve()
                a, b = [v for i, v in enumerate(values) if i != held]
                error = np.max(abs(0.5 * (a + b) - values[held]), axis=-1)
                for label in [State.SUPPORTED, State.DISPUTED]:
                    roi = new & valid[held] & (state == label)
                    rows.append(
                        {
                            "mode": mode,
                            "scene": scene,
                            "held": held + 1,
                            "group": label.name,
                            "new": new.sum(),
                            "n": roi.sum(),
                            "bad": ((error > 0.04) & roi).sum(),
                            "mean_error": error[roi].mean() if roi.any() else "",
                        }
                    )
    write(out / "photos.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.data, args.out)
