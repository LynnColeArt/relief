"""Compare the native surface tree with its starting connected regions."""

import argparse
import csv
import ctypes as ct
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from portrait.volume import spectral
from references import read
from scene import library, solve


@cache
def kernel():
    lib = library(Path("zig-out/ComfyUI-Relief/librelief_comfy.so"))

    def buf(t):
        return np.ctypeslib.ndpointer(dtype=t, flags="C_CONTIGUOUS")

    plane = buf(np.float32)
    lib.relief_ownership.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        plane,
        plane,
        ct.c_float,
        ct.c_float,
        ct.c_float,
        ct.c_uint8,
        buf(np.uint32),
        buf(np.uint8),
        plane,
        buf(np.uintp),
    ]
    lib.relief_ownership.restype = ct.c_char_p
    return lib


def infer(rgb):
    h, w = rgb.shape[:2]
    z, _, leaves, summary = solve(kernel(), rgb, 0.65)
    constant = np.empty_like(leaves)
    labels = np.empty_like(leaves)
    kind = np.empty((h, w), np.uint8)
    fit = np.empty_like(z)
    stats = np.zeros(6, np.uintp)
    for ceiling, out in [(0, constant), (2, labels)]:
        status = kernel().relief_ownership(
            w, h, rgb, z, 400, 0.10, 0.30, ceiling, out, kind, fit, stats
        )
        if status != b"ok":
            raise ValueError(status)
    assert stats[0] == summary[0] and stats[1] == sum(stats[2:5])
    assert np.all((fit >= 0) & (fit <= 1))
    owner = np.empty(int(stats[0]), np.uint32)
    owner[leaves] = labels
    assert np.array_equal(owner[leaves], labels)
    return (leaves, constant, labels), z, fit, kind, stats


def stability(a, b):
    # Adjusted Rand index, invariant to label permutations and chance corrected.
    h, w = a.shape
    b = b[
        np.floor((np.arange(h) + 0.5) * b.shape[0] / h).astype(int)[:, None],
        np.floor((np.arange(w) + 0.5) * b.shape[1] / w).astype(int),
    ]

    def pairs(labels):
        counts = np.bincount(labels.ravel()).astype(float)
        return counts @ (counts - 1)

    aa, bb = pairs(a), pairs(b)
    both = pairs(a * (int(b.max()) + 1) + b)
    chance = aa * bb / (a.size * (a.size - 1))
    denom = (aa + bb) / 2 - chance
    return (both - chance) / denom if denom else 1.0


def occlusion(rgb, index):
    # Analytic object with a continuous silhouette but multiple reflectances.
    h, w = rgb.shape[:2]
    rng = np.random.default_rng(index)
    y, x = np.mgrid[:h, :w]
    x = (x / w - rng.uniform(0.32, 0.68)) / 0.23
    y = (y / h - rng.uniform(0.32, 0.68)) / 0.26
    angle = rng.uniform(-1.2, 1.2)
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    power = (2, 4, 12)[index % 3]
    mask = abs(u) ** power + abs(v) ** power < 1
    bands = (np.floor((u + 1) * 3) % 2) * rng.uniform(0.05, 0.35)
    base = rng.uniform(0.25, 0.65, 3)
    obj = np.clip(base + (0.09 * v + bands)[..., None], 0, 1) ** 2
    return np.where(mask[..., None], obj, rgb).astype(np.float32), mask


def overlap(labels, truth):
    # Oracle best single region. Ground truth is used only in scoring.
    area = np.bincount(labels.ravel())
    inside = np.bincount(labels[truth], minlength=len(area))
    iou = inside / (truth.sum() + area - inside)
    i = iou.argmax()
    return iou[i], inside[i] / area[i], inside[i] / truth.sum()


def probe(labels, points):
    h, w = labels.shape
    a, b, c = [labels[int(y * h / 100), int(x * w / 100)] for x, y in points]
    return int(a == b), int(a != c), int(a == b and a != c)


def regions(im, ids):
    sizes = np.bincount(ids.ravel())
    sums = np.stack(
        [
            np.bincount(ids.ravel(), weights=c.ravel())
            for c in np.asarray(im).transpose(2, 0, 1)
        ],
        axis=1,
    )
    return Image.fromarray(np.uint8(np.rint((sums / sizes[:, None])[ids])))


def evaluate(job):
    args, row, points = job
    index = int(row["id"])
    with read(args.root / row["name"]) as source:
        source.thumbnail((512, 512))
        im = ImageOps.exif_transpose(source).convert("RGB")
    t = np.arange(256, dtype=np.float32) / 255
    lut = np.where(t <= 0.04045, t / 12.92, ((t + 0.055) / 1.055) ** 2.4)
    rgb = lut[np.asarray(im)]
    ids, z, fit, kind, stats = infer(rgb)
    small = infer(
        lut[
            np.asarray(
                im.resize(
                    tuple(round(s * 0.75) for s in im.size), Image.Resampling.LANCZOS
                )
            )
        ]
    )[0]
    test, truth = occlusion(rgb, index)
    synthetic = infer(test)[0]
    record = {
        "id": index,
        **dict(
            zip(
                [
                    "leaves",
                    "owners",
                    "constant",
                    "plane",
                    "quadratic",
                    "prior_fallback",
                ],
                map(int, stats),
            )
        ),
    }
    folder = args.out / str(index)
    folder.mkdir()
    im.save(folder / "source.jpg", quality=92)
    record["constant_only_owners"] = int(ids[1].max()) + 1
    for j, name in enumerate(["base", "constant_only", "tree"]):
        record[name + "_ari"] = stability(ids[j], small[j])
        for key, value in zip(
            ["iou", "precision", "recall"], overlap(synthetic[j], truth)
        ):
            record[name + "_" + key] = value
        for key, value in zip(
            ["same", "different", "both"], probe(ids[j], points) if points else [""] * 3
        ):
            record[name + "_" + key] = value
        regions(im, ids[j]).save(folder / (name + ".png"))
        Image.fromarray(ids[j].astype("uint16")).save(folder / (name + "-ids.png"))
    spectral(kernel(), fit).save(folder / "fit.png")
    spectral(kernel(), z).save(folder / "input.png")
    Image.fromarray(
        np.array([[72, 82, 110], [38, 185, 166], [249, 179, 76]], np.uint8)[kind]
    ).save(folder / "models.png")
    return record


def gallery(out, probes):
    with (out / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["points"] = probes.get(int(r["id"]))
        for key in ("base", "constant_only", "tree"):
            folder = out / r["id"]
            with Image.open(folder / (key + "-ids.png")) as im:
                codes = (np.asarray(im, dtype=np.uint32) + 1) * np.uint32(0x9E3779)
            color = np.stack([(codes >> (8 * i)) & 255 for i in range(3)], axis=2)
            Image.fromarray(color.astype(np.uint8)).save(folder / (key + "-color.png"))
    template = Path(__file__).with_suffix(".html").read_text()
    (out / "index.html").write_text(template.replace("/*DATA*/", json.dumps(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    probes = {}
    if args.probes:
        with args.probes.open() as f:
            for r in csv.DictReader(f):
                probes[int(r["id"])] = [
                    (float(r[c + "x"]), float(r[c + "y"])) for c in "abc"
                ]
    with (args.baseline / "results.csv").open() as f:
        files = [row for row in csv.DictReader(f) if row["changed"]]
    args.out.mkdir(parents=True, exist_ok=False)
    with (
        ProcessPoolExecutor(args.workers) as pool,
        (args.out / "results.csv").open("w") as f,
    ):
        for i, result in enumerate(
            pool.map(evaluate, ((args, r, probes.get(int(r["id"]))) for r in files))
        ):
            if i == 0:
                writer = csv.DictWriter(f, result.keys())
                writer.writeheader()
            writer.writerow(result)
            f.flush()
    gallery(args.out, probes)
