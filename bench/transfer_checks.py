"""Check geometry on known scenes and sensitivity to an unused image perturbation."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from geometry_diffusion import SCENES
from identity_score import write
from physical_fusion import read
from PIL import Image
from s0 import nodes, score
from s0_fixtures import cases
from s2 import jpeg
from scipy.stats import spearmanr
from transfer_maps import bands, combine, hypotheses, protect


def estimate(node, source):
    maps, weight = combine(hypotheses(node, source)[1])

    # Compare the delivered 8-bit maps throughout, including G25.
    def exported(z):
        return np.rint(255 * (1 - (1 - z).astype("f"))) / 255

    maps = {k: exported(v).astype(float) for k, v in maps.items()}
    maps["oriented"] = exported(protect(maps["base"], maps["adaptive"])).astype(float)
    return maps, weight


def probe_orders(name, maps, truth, weight):
    # Same valid, separated points in each map. One disparity pixel is
    # three stored levels. Predictions within one display level abstain.
    truth = truth.astype(float)
    for axis in (0, 1):

        def pair(a, axis=axis):
            b = a.swapaxes(0, axis)
            return b[:-8], b[8:]

        a, b = pair(truth)
        use = (a > 0) & (b > 0) & (abs(a - b) >= 3)
        confidence = np.minimum(*pair(weight))[use]
        lo, hi = np.quantile(confidence, [0.25, 0.75])
        for arm, z in maps.items():
            x, y = pair(z)
            margin = np.sign(a - b)[use] * (x - y)[use] * 255
            for label, subset in [
                ("all", np.ones_like(margin, bool)),
                ("unstable", confidence <= lo),
                ("stable", confidence >= hi),
            ]:
                yield {
                    "scene": name,
                    "axis": axis,
                    "arm": arm,
                    "group": label,
                    "total": int(subset.sum()),
                    "correct": int((margin[subset] > 1.5).sum()),
                    "reversed": int((margin[subset] < -1.5).sum()),
                }


def audit(root, physical, out):
    out.mkdir(exist_ok=True, parents=True)
    node = nodes()
    rows = []
    for name in SCENES:
        with Image.open(root / f"{name}.png") as im:
            source = np.array(im.convert("RGB"))
        clean, weights = estimate(node, source)
        changed, _ = estimate(node, jpeg(source, 85))
        for arm, z in clean.items():
            delta = abs(z - changed[arm])
            detail = abs(bands(z)[2] - bands(changed[arm])[2])
            lo, hi = np.quantile(weights, [0.25, 0.75])
            rows.append(
                {
                    "scene": name,
                    "arm": arm,
                    "mae": delta.mean(),
                    "fine_mae": detail.mean(),
                    "unstable": detail[weights <= lo].mean(),
                    "stable": detail[weights >= hi].mean(),
                }
            )
        print(name, flush=True)
    write(out / "jpeg.csv", rows)
    rows = []
    for name, f in cases():
        maps, _ = estimate(node, f.rgb)
        for arm, z in maps.items():
            rows.append(dict(scene=name, arm=arm, **score(f, 1 - z)))
    write(out / "controls.csv", rows)
    rows = []
    probes = []
    for name in ("Wood1", "Plastic", "Lampshade2", "Monopoly", "Bowling2", "Baby3"):
        with ZipFile(physical / (name + ".zip")) as z:
            a = cv.cvtColor(read(z, name, 1, 1), cv.COLOR_BGR2RGB)
            truth = cv.imdecode(np.frombuffer(z.read(name + "/disp1.png"), np.uint8), 0)
        maps, weight = estimate(node, a)
        probes.extend(probe_orders(name, maps, truth, weight))
        valid = truth > 0
        for arm, h in maps.items():
            rows.append(
                {
                    "scene": name,
                    "arm": arm,
                    "rho": spearmanr(h[valid], truth[valid]).statistic,
                }
            )
    write(out / "geometry.csv", rows)
    write(out / "probes.csv", probes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "physical", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    audit(a.root, a.physical, a.out)
