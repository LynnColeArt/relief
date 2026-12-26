"""Run the native scene solver on the same input files as references.py."""

import argparse
import csv
import ctypes as ct
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from portrait.volume import kernel, spectral
from references import read, score_pairs


@cache
def library(path):
    lib = kernel(path)
    plane = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    lib.relief_scene.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        plane,
        ct.c_float,
        ct.c_float,
        np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS"),
        plane,
        plane,
        np.ctypeslib.ndpointer(np.uintp, flags="C_CONTIGUOUS"),
    ]
    lib.relief_scene.restype = ct.c_char_p
    return lib


def solve(lib, rgb, vertical, scale=400):
    h, w, _ = rgb.shape
    ids = np.empty((h, w), np.uint32)
    depth, prior = np.empty((2, h, w), np.float32)
    stats = np.empty(3, np.uintp)
    status = lib.relief_scene(w, h, rgb, scale, vertical, ids, depth, prior, stats)
    if status != b"ok":
        raise RuntimeError(status)
    return depth, prior, ids, stats


def evaluate(job):
    args, row = job
    with read(args.root / row["name"]) as source:
        source.thumbnail((512, 512))
        im = ImageOps.exif_transpose(source).convert("RGB")
    lut = np.arange(256, dtype=np.float32) / 255
    rgb = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4)[
        np.asarray(im)
    ]
    lib = library(args.library)
    depth, prior, ids, stats = solve(lib, rgb, 0.65)
    isolated = solve(lib, rgb, 0)[0]
    regions, junctions, conflicts = map(int, stats)
    assert ids.max() + 1 == regions
    folder = args.out / row["id"]
    folder.mkdir()
    im.save(folder / "source.jpg", quality=90)
    means = (
        np.stack(
            [
                np.bincount(ids.ravel(), weights=c.ravel())
                for c in np.asarray(im).transpose(2, 0, 1)
            ],
            axis=1,
        )
        / np.bincount(ids.ravel())[:, None]
    )
    Image.fromarray(np.rint(means[ids]).astype("uint8")).save(folder / "regions.png")
    spectral(lib, depth).save(folder / "depth.png")
    spectral(lib, np.clip(0.5 + 4 * (isolated - 0.5), 0, 1)).save(
        folder / "junctions.png"
    )
    for filename, z in [("near", depth), ("prior", prior), ("isolated", isolated)]:
        assert np.all((z >= 0) & (z <= 1))
        Image.fromarray(np.rint((1 - z) * 65535).astype("uint16")).save(
            folder / (filename + ".png")
        )
    return {
        "id": row["id"],
        "name": row["name"],
        "regions": regions,
        "junctions": junctions,
        "conflicts": conflicts,
        "changed": round(float(np.mean(np.abs(depth - prior) > 0.02)), 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--library",
        type=Path,
        default=Path("zig-out/ComfyUI-Relief/librelief_comfy.so"),
    )
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--pairs", type=Path)
    args = parser.parse_args()
    with (args.baseline / "results.csv").open() as f:
        files = [row for row in csv.DictReader(f) if row["changed"]]
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(evaluate, ((args, row) for row in files)))
    with (args.out / "results.csv").open("w") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    template = Path(__file__).with_name("references.html").read_text()
    (args.out / "index.html").write_text(
        template.replace("/*ROWS*/", json.dumps(rows).replace("<", r"\u003c"))
    )
    if args.pairs:
        for key in ("near", "prior", "isolated"):
            score_pairs(args.out, rows, args.pairs, key)


if __name__ == "__main__":
    main()
