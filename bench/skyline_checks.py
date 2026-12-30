"""Evaluate trace registration separately from downstream image placement."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from channel_checks import RIDGE_X, RIDGE_Y, fixture
from channel_lab import strata
from chroma_lab import rgb
from identity_score import write
from ownership_votes import LUMA
from physical_fusion import read
from skyline import normalize, register
from skyline_lab import LIGHTS, lighting


def fits(y):
    return {
        "old": strata(y),
        "normalized": strata(normalize(y)),
        "connected": register(y),
    }


def audit(image, physical, out):
    source = rgb(image)
    rows = []
    reference = {}
    for light in (*LIGHTS, "bright", "haze", "reverse"):
        a = np.rint(255 * lighting(source, light)).astype("uint8")
        y = (cv.resize(a, (512, 384), interpolation=cv.INTER_AREA) / 255.0) @ LUMA
        for arm, traces in fits(y).items():
            row = {
                "light": light,
                "arm": arm,
                "found": int(traces is not None),
                "mae": "",
                "bias": "",
                "drift": "",
                "p95": "",
            }
            if traces is not None:
                ridge = traces[0]
                delta = abs(ridge - reference.setdefault(arm, ridge))
                err = ridge[RIDGE_X] - RIDGE_Y
                row.update(
                    mae=abs(err).mean(),
                    bias=err.mean(),
                    drift=delta.mean(),
                    p95=np.quantile(delta, 0.95),
                )
            rows.append(row)
    write(out / "registration.csv", rows)
    rows = []
    for seed in range(24):
        a, truth, front = fixture(seed)
        j = np.arange(len(a))[:, None]
        for case, y in (
            ("bright", a),
            ("dim", 0.55 * a),
            ("snow", np.where((j >= truth) & (j < front), 0.95, a)),
            ("missing", np.where(j < front, 0.77, a)),
            ("inverted", a[::-1]),
        ):
            for arm, traces in fits(y).items():
                rows.append(
                    {
                        "seed": seed,
                        "case": case,
                        "arm": arm,
                        "found": int(traces is not None),
                        "mae": ""
                        if traces is None or case in ("missing", "inverted")
                        else abs(truth - traces[0]).mean(),
                    }
                )
    write(out / "synthetic.csv", rows)
    rows = []
    for file in sorted(physical.glob("*.zip")):
        with ZipFile(file) as z:
            for light in (1, 2, 3):
                a = read(z, file.stem, 1, light)
                y = cv.cvtColor(a, cv.COLOR_BGR2GRAY) / 255.0
                rows.append(
                    {
                        "scene": file.stem,
                        "light": light,
                        **{k: int(v is not None) for k, v in fits(y).items()},
                    }
                )
    write(out / "indoor.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("image", "physical", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    audit(a.image, a.physical, a.out)
