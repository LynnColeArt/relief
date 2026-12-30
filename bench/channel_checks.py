"""G26 and G29. Boundary selectivity, false layers and held-out sampler noise."""

import argparse
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from channel_lab import channels, strata
from diffusion_score import gray, score
from fixed_diffusion import execute
from geometry_diffusion import build
from identity_score import write
from physical_fusion import read
from PIL import Image
from s0 import nodes
from scipy.stats import spearmanr
from transfer_checks import estimate

RIDGE_X = [0, 50, 95, 140, 190, 220, 285, 330, 400, 460, 510]
RIDGE_Y = [212, 230, 235, 239, 220, 215, 213, 215, 226, 224, 219]


EXTRA = (40111, 59833)
TEST = ("orientedcolor", "layerscolor")


def fixture(seed):
    rng = np.random.default_rng(seed)
    x = np.arange(512)
    y = np.arange(384)[:, None]
    ridge = rng.uniform(140, 210) + 10 * np.sin(x / rng.uniform(24, 70))
    front = ridge + rng.uniform(26, 64)
    image = np.where(y < ridge, 0.77, 0.52)
    image = np.where(y < front, image, rng.uniform(0.1, 0.8, image.shape))
    return image, ridge, front


def checks(previous, data, out):
    rows = []
    for seed in range(24):
        y, ridge, front = fixture(seed)
        for label, test in (
            ("layered", y),
            ("dim", 0.6 * y),
            ("inverted", y[::-1]),
            ("no_ridge", np.where(np.arange(len(y))[:, None] < front, 0.77, y)),
        ):
            traces = strata(test)
            rows.append(
                {
                    "seed": seed,
                    "case": label,
                    "detected": int(traces is not None),
                    "ridge_mae": ""
                    if traces is None
                    else abs(traces[0] - ridge).mean(),
                    "front_mae": ""
                    if traces is None
                    else abs(traces[1] - front).mean(),
                }
            )
    write(out / "fixtures.csv", rows)
    rows = []
    y = gray(previous / "field-source.png")
    for gain in (0.65, 0.8, 0.9, 1, 1.1, 1.25):
        for flip in (False, True):
            a = y[:, ::-1] if flip else y
            traces = strata((gain * a).clip(0, 1))
            # Approximate hand marks from the original. Used only for scoring.
            x = np.array(RIDGE_X)
            for edge, marks in enumerate(
                (RIDGE_Y, [253, 251, 252, 254, 251, 250, 247, 248, 246, 239, 232])
            ):
                rows.append(
                    {
                        "gain": gain,
                        "flip": int(flip),
                        "edge": edge,
                        "detected": int(traces is not None),
                        "mae": ""
                        if traces is None
                        else abs(traces[edge][511 - x if flip else x] - marks).mean(),
                    }
                )
    write(out / "landmarks.csv", rows)
    rows = []
    node = nodes()
    for path in sorted(data.glob("*.zip")):
        name = path.stem
        with ZipFile(path) as z:
            image = read(z, name, 1, 1)
            truth = cv.imdecode(np.frombuffer(z.read(name + "/disp1.png"), np.uint8), 0)
        source = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        maps, weight = estimate(node, source)
        lum = cv.cvtColor(image, cv.COLOR_BGR2GRAY) / 255.0
        vis, local, guide, traces = channels(
            lum, (weight - 0.25) / 0.75, maps["base"], maps["oriented"]
        )
        valid = truth > 0
        # Compare visibility and stability at measured disparity jumps and
        # flat pairs. Restrict both endpoints to valid disparities.
        delta = abs(np.diff(truth.astype(float), axis=1))
        ok = valid[:, :-1] & valid[:, 1:]
        edges = ok & (delta >= 9)
        flat = ok & (delta == 0)

        def rank(z, truth=truth, valid=valid):
            return spearmanr(truth[valid], np.rint(255 * z[valid])).statistic

        rows.append(
            {
                "scene": name,
                "traces": int(traces is not None),
                "visible_edge": vis[:, :-1][edges].mean(),
                "visible_flat": vis[:, :-1][flat].mean(),
                "stable_edge": ((weight[:, :-1][edges] - 0.25) / 0.75).mean(),
                "stable_flat": ((weight[:, :-1][flat] - 0.25) / 0.75).mean(),
                "oriented": rank(maps["oriented"]),
                "local": rank(local),
                "layers": rank(guide),
            }
        )
        print(name, flush=True)
    write(out / "stereo.csv", rows)


def extra(previous, out, server):
    rows = []
    for name in ("field", "apples"):
        copyfile(
            previous / f"{name}-orientedcolor.png", out / f"{name}-orientedcolor.png"
        )
        source = gray(out / f"{name}-source.png")
        for seed in EXTRA:
            if server:
                execute(server, build(name, seed, *source.shape[::-1], TEST), out)
            for arm in TEST:
                with Image.open(out / f"{name}-{arm}-{seed}.png") as im:
                    sample = (
                        np.asarray(
                            im.convert("L").resize(source.shape[::-1]), dtype="f"
                        )
                        / 255
                    )
                rows.append(
                    dict(scene=name, arm=arm, seed=seed, **score(source, sample))
                )
    write(out / "extra.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--physical", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    if a.physical:
        checks(a.previous, a.physical, a.out)
    else:
        extra(a.previous, a.out, a.server)
