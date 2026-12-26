"""Local-only review page. Never commit private rasters or landmark arrays."""

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np
from screen import REGIONS


def tier(row):
    if row["tier"] == "strict" and int(row["closer_of20"]) >= 18:
        return "shortlist"
    return row["tier"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    folder = args.folder
    with (folder / "audit.csv").open() as f:
        rows = list(csv.DictReader(f))
    rng = np.random.default_rng(512)
    labels = ["shortlist", "strict", "coarse", "fail", "unscored"]
    samples = []

    def embed(path):
        return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()

    with np.load(folder / "measurements.npz") as a:
        src = a["source"]
        photo = a["photo"]
        keys = a["key"]
    ids = [i for region in REGIONS.values() for i in region]
    for name in labels:
        subset = [
            i
            for i, r in enumerate(rows)
            if r["partition"] == "train" and tier(r) == name
        ]
        for i in rng.choice(subset, 6, replace=False):
            row = rows[i]
            key = row["key"]
            assert key == keys[i]
            paths = [folder / (key + s + ".png") for s in ("-source", "-photo", "")]
            if args.data:
                paths = [
                    args.data / "flame-comfy-dns-1000-v2" / paths[0].name,
                    args.data / "flame-comfy-dn-full-v1" / paths[1].name,
                    folder / "geometry/train" / paths[2].name,
                ]
            points = np.column_stack([src[i, ids], photo[i, ids]])
            samples.append(
                {
                    "key": key,
                    "tier": name,
                    "median": row["median"],
                    "p90": row["p90"],
                    "edge": row["edge4"],
                    "source": embed(paths[0]),
                    "photo": embed(paths[1]),
                    "geometry": embed(paths[2]) if name == "shortlist" else None,
                    "points": points.round(2).tolist()
                    if np.isfinite(points).all()
                    else [],
                }
            )
    template = Path(__file__).with_name("review.html").read_text()
    (folder / "portrait.html").write_text(
        template.replace("__PAIRS__", json.dumps(samples, allow_nan=False))
    )


if __name__ == "__main__":
    main()
