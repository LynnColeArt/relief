"""Signed spatial correlations. Render fidelity and real-image stability are different tests."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import photos
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter


def correlation(a, b):
    a = a.astype(np.float64) - a.mean(dtype=np.float64)
    b = b.astype(np.float64) - b.mean(dtype=np.float64)
    denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / denom) if denom > 0 else np.nan


def scores(a, b, mask):
    def fine(x):
        return x[..., 1] - gaussian_filter(x[..., 1], 4)

    return [correlation(a[..., k][mask], b[..., k][mask]) for k in range(3)] + [
        correlation(fine(a)[mask], fine(b)[mask])
    ]


def load(path, sha=None):
    if sha and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(path)
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def estimate(path, sha=None):
    h, _, _ = photos.solve(load(path, sha))
    return np.rint(photos.geometry(h) * 255) / 255


def reference(job):
    root, out, row, landmarks, library = job
    photos.LIB = library
    key = row["key"]
    truth = (
        load(
            out / "geometry" / row["conditioning_image"], row["condition_sha256"]
        ).astype(np.float32)
        / 255
    )
    mesh = estimate(root / "data/flame-comfy-dns-1000-v2" / (key + "-source.png"))
    candidate = estimate(root / row["image"], row["photo_sha256"])
    result = []
    for region, indices in {
        "eyes": [33, 133, 159, 145, 362, 263, 386, 374],
        "nose": [168, 6, 197, 4, 1, 98, 327],
        "mouth": [61, 291, 0, 17, 13, 14, 78, 308],
    }.items():
        image = Image.new("L", (512, 512))
        draw = ImageDraw.Draw(image)
        for x, y in landmarks[indices]:
            draw.ellipse((x - 12, y - 12, x + 12, y + 12), fill=255)
        mask = (np.asarray(image) > 0) & (truth[:, :, 0] > 0)
        for kind, x in [("render", mesh), ("candidate", candidate)]:
            result.append([key, kind, region, *scores(x, truth, mask)])
    return result


def stability(job):
    root, out, row = job
    name = Path(row["image"]).name
    original = (
        load(out / row["conditioning_image"], row["map_sha256"]).astype(np.float32)
        / 255
    )
    high = estimate(root / "pose_crops_male_1024" / name)
    down = high.reshape(512, 2, 512, 2, 3).mean((1, 3))
    x, y, u, v = row["face_box"]
    mask = np.zeros((512, 512), bool)
    mask[y:v, x:u] = True
    return [[name, "resolution", "face", *scores(original, down, mask)]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference-library", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.reference_library:
        with np.load(args.out / "measurements.npz") as z:
            points = dict(zip(z["key"], z["source"], strict=True))
        with (args.out / "geometry/review.jsonl").open() as f:
            rows = [r for r in map(json.loads, f) if r["partition"] == "test"]
        jobs = [
            (args.root, args.out, r, points[r["key"]], args.reference_library)
            for r in rows
        ]
        fn = reference
        name = "reference.csv"
    else:
        with (args.out / "manifest.jsonl").open() as f:
            rows = [
                r
                for r in map(json.loads, f)
                if r["image"].startswith("pose_crops_male/")
                and r["native_side"] >= 1024
            ]
        if len(rows) != 1097:
            raise ValueError("expected the full paired cohort")
        jobs = [
            (args.root, args.out, r)
            for r in np.random.default_rng(4204).choice(rows, 128, replace=False)
        ]
        fn = stability
        name = "stability.csv"
    with ProcessPoolExecutor(args.workers) as pool, (args.out / name).open("w") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            ["key", "kind", "region", "depth", "relief", "curvature", "fine"]
        )
        for batch in pool.map(fn, jobs):
            writer.writerows(batch)
    print(name, len(jobs))


if __name__ == "__main__":
    main()
