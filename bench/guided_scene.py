"""Measure ordinal margins and abstention without using vertical position."""

import csv
import ctypes as ct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from boundary import linear
from guided import diagnose, library
from joint import bridge, write_table
from PIL import ImageOps
from references import patch_median, read
from scene import solve


def measure(row):
    root, images, out = map(Path, sys.argv[1:4])
    path = root / row["name"] if row["id"] != "boat" else Path(sys.argv[4])
    with read(path) as source:
        im = ImageOps.exif_transpose(source).convert("RGB")
        if row["id"] == "boat":
            im = im.crop((0, 0, im.width // 2, im.height))
        im.thumbnail((512, 512))
    rgb = linear[np.asarray(im)]
    base, _, ids, stats = solve(bridge(), rgb, 0)
    vertical = solve(bridge(), rgb, 0.65)[0]
    new, support = np.empty((2, *base.shape), np.float32)
    counts = np.zeros(2, np.uintp)
    fn = library().enclosure
    f = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS"),
        f,
        f,
        f,
        np.ctypeslib.ndpointer(np.uintp, flags="C_CONTIGUOUS"),
    ]
    fn.restype = ct.c_char_p
    status = fn(*base.shape[::-1], ids, base, new, support, counts)
    if status != b"ok":
        raise ValueError(status)
    _maps, clean = diagnose(rgb, new, np.ones_like(base))
    result = {
        "id": row["id"],
        "regions": stats[0],
        "junctions": stats[1],
        "runs": counts[0],
        "coverage": counts[1] / base.size,
        "change": np.mean(abs(new - base)),
        "chroma_change": np.mean(abs(clean - rgb)),
        "pair": "",
        "baseline": "",
        "enclosed": "",
        "vertical": "",
        "hint": "",
        "distinct": "",
    }
    with (images / "pairs.csv").open() as stream:
        pairs = {r["name"]: r for r in csv.DictReader(stream)}
    if row["name"] in pairs or row["id"] == "boat":
        if row["id"] == "boat":
            result["pair"] = "Sail / sky"
            x, y, u, v = 0.565, 0.51, 0.25, 0.26
        else:
            r = pairs[row["name"]]
            result["pair"] = r["pair"]
            x, y, u, v = [float(r[k]) for k in ("near_x", "near_y", "far_x", "far_y")]
        h, w = ids.shape
        near = ids[int(y * h), int(x * w)]
        far = ids[int(v * h), int(u * w)]
        result["distinct"] = int(near != far)
        hinted = new.copy()
        if near != far:
            apply = library().ordinal
            apply.argtypes = [
                ct.c_size_t,
                ct.c_size_t,
                fn.argtypes[2],
                f,
                ct.c_uint32,
                ct.c_uint32,
                f,
            ]
            apply.restype = ct.c_char_p
            status = apply(w, h, ids, new, near, far, hinted)
            if status != b"ok":
                raise ValueError(status)
        if row["id"] == "boat":
            np.savez(
                out / "boat.npz",
                rgb=np.asarray(im),
                base=base,
                vertical=vertical,
                new=new,
                support=support,
                ids=ids,
                hinted=hinted,
            )
        for k, z in [
            ("baseline", base),
            ("enclosed", new),
            ("vertical", vertical),
            ("hint", hinted),
        ]:
            result[k] = patch_median(z, u, v) - patch_median(z, x, y)
    return result


if __name__ == "__main__":
    with (Path(sys.argv[2]) / "results.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["changed"]]
    rows.append({"id": "boat", "name": "boat"})
    with ProcessPoolExecutor(6) as pool:
        write_table(Path(sys.argv[3]) / "scene.csv", pool.map(measure, rows))
