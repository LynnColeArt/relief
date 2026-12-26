"""Compare automatic architecture refinement against scene ordering and known grids."""

import argparse
import csv
import ctypes as ct
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from facade import render
from PIL import Image, ImageOps
from portrait.volume import spectral
from references import read
from scene import library, solve


@cache
def kernel():
    lib = library(Path("zig-out/ComfyUI-Relief/librelief_comfy.so"))
    plane = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    lib.relief_architecture.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        plane,
        plane,
        plane,
        ct.c_float,
        plane,
    ]
    lib.relief_architecture.restype = ct.c_char_p
    return lib


def refine(rgb, base, detail):
    z = base.copy()
    mask = np.empty_like(z)
    stats = np.empty(3, np.float32)
    h, w = base.shape
    status = kernel().relief_architecture(w, h, rgb, z, mask, detail, stats)
    if status != b"ok":
        raise RuntimeError(status)
    assert np.all((z >= 0) & (z <= 1)) and np.all((mask >= 0) & (mask <= 1))
    assert np.array_equal(z[mask == 0], base[mask == 0])
    return z, mask, stats


def score(job):
    out, root, row = job
    with read(root / row["name"]) as source:
        source.thumbnail((512, 512))
        im = ImageOps.exif_transpose(source).convert("RGB")
    table = np.arange(256, dtype=np.float32) / 255
    rgb = np.where(table <= 0.04045, table / 12.92, ((table + 0.055) / 1.055) ** 2.4)[
        np.asarray(im)
    ]
    base = solve(kernel(), rgb, 0.65)[0]
    z, mask, (k, weight, count) = refine(rgb, base, 0.045)
    delta = 0.0
    if count:
        plane = refine(rgb, base, 0)[0]
        delta = float(np.max(np.abs(plane - z)))
        assert delta < 0.04501
        folder = out / row["id"]
        folder.mkdir()
        im.save(folder / "source.png")
        for name, data in [("baseline", base), ("plane", plane), ("detail", z)]:
            spectral(kernel(), data).save(folder / (name + ".png"))
        Image.fromarray(np.uint8(np.rint(mask * 255))).save(folder / "selection.png")
        Image.fromarray(np.uint16(np.rint((1 - z) * 65535))).save(folder / "near.png")
    return row["id"], k, weight, int(count), delta


def synthetic(out):
    rows = []
    for k in [-1.2, -0.8, -0.4, -0.2, 0, 0.2, 0.4, 0.8, 1.2]:
        for seed in range(10):
            rgb = np.float32(render(k, seed))
            w = rgb.shape[1]
            x = (np.arange(w) - (w - 1) / 2) / w
            truth = 0.5 * (1 - k * x)
            base = solve(kernel(), rgb, 0.65)[0]
            plane, _, (pred, weight, _) = refine(rgb, base, 0)
            detail = refine(rgb, base, 0.045)[0]
            rows.append(
                (
                    k,
                    seed,
                    pred,
                    weight,
                    *(np.mean(abs(z - truth)) for z in [base, plane, detail]),
                )
            )
    with (out / "grids.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["k", "seed", "estimate", "weight", "base_mae", "plane_mae", "detail_mae"]
        )
        writer.writerows(rows)
    a = np.asarray(rows)
    print(
        "correct, reversed, abstained tilted, accepted flat",
        sum(a[:, 0] * a[:, 2] > 0),
        sum(a[:, 0] * a[:, 2] < 0),
        sum((a[:, 0] != 0) & (a[:, 2] == 0)),
        sum((a[:, 0] == 0) & (a[:, 2] != 0)),
    )
    print("mean absolute error", a[:, 4:].mean(axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--references", type=Path, nargs=2, metavar=("ROOT", "BASELINE")
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    synthetic(args.out)
    if args.references:
        root, baseline = args.references
        with (baseline / "results.csv").open() as f:
            files = [row for row in csv.DictReader(f) if row["changed"]]
        with ProcessPoolExecutor(5) as pool, (args.out / "results.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "gradient", "weight", "windows", "max_detail"])
            writer.writerows(pool.map(score, ((args.out, root, row) for row in files)))
