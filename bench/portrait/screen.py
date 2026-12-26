"""Screen projected agreement. No generated target is certified by this test."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# Use a sparse face outline and central features. Exclude irises.
REGIONS = {
    "eyes": [33, 133, 159, 145, 362, 263, 386, 374],
    "nose": [168, 6, 197, 4, 1, 98, 327],
    "mouth": [61, 291, 0, 17, 13, 14, 78, 308],
    "jaw": [152, 172, 397, 234, 454, 148, 377],
}
RULES = {"strict": (4, 8, 6, 1, 0.75), "coarse": (6, 12, 9, 2, 0.75)}


def metrics(source, photo):
    ids = [i for region in REGIONS.values() for i in region]
    dist = np.linalg.norm(source[:, ids] - photo[:, ids], axis=-1)
    parts = np.split(dist, np.cumsum(list(map(len, REGIONS.values())))[:-1], axis=1)
    return np.column_stack(
        [
            np.median(dist, axis=1),
            np.percentile(dist, 90, axis=1),
            *[np.median(x, axis=1) for x in parts],
        ]
    )


def passes(m, edge, rule):
    median, p90, region, col, fraction = RULES[rule]
    return (
        (m[:, 0] <= median)
        & (m[:, 1] <= p90)
        & (m[:, 2:].max(1) <= region)
        & (edge[:, col] >= fraction)
    )


def analyze(data, out):
    keys, split, src, photo, edge = [
        data[k] for k in ("key", "split", "source", "photo", "edge")
    ]
    assert len(keys) == len(set(keys)) == 12000
    identity = np.array([k.rsplit("-v", 1)[0] for k in keys])
    view = np.array([int(k[-2:]) for k in keys])
    assert len(set(zip(identity, split, strict=True))) == len(set(identity)) == 1000
    assert np.array_equal(np.bincount(view), np.full(12, 1000))
    m = metrics(src, photo)
    found = (data["source_count"] == 1) & (data["photo_count"] == 1)
    assert np.array_equal(found, np.isfinite(m).all(1))
    tight = passes(m, edge, "strict")
    broad = passes(m, edge, "coarse")
    # Negative control reuses the correct contour to isolate landmark discrimination.
    # Compare only detected faces within the same partition and camera view.
    rng = np.random.default_rng(321)
    wrong = np.zeros(len(keys), int)
    closer = np.zeros(len(keys), int)
    for part in np.unique(split):
        for v in range(12):
            ids = np.flatnonzero((split == part) & (view == v) & found)
            if len(ids) < 2:
                continue
            for _ in range(20):
                order = rng.permutation(ids)
                other = metrics(src[np.roll(order, 1)], photo[order])
                wrong[order] += passes(other, edge[order], "strict")
                closer[order] += m[order, 0] < other[:, 0]
    # One output per candidate even if neither detector returned a face.
    header = [
        "key",
        "partition",
        "photo_sha256",
        "view",
        "yaw",
        "pitch",
        "roll",
        "source_faces",
        "photo_faces",
        "median",
        "p90",
        *REGIONS,
        "edge2",
        "edge4",
        "edge8",
        "edge_visible",
        "tier",
        "wrong_strict_of20",
        "closer_of20",
    ]
    tiers = np.select([~found, tight, broad], ["unscored", "strict", "coarse"], "fail")
    with (out / "audit.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        for i, key in enumerate(keys):
            writer.writerow(
                [
                    key,
                    split[i],
                    data["sha"][i],
                    view[i],
                    *data["pose"][i],
                    data["source_count"][i],
                    data["photo_count"][i],
                    *[
                        round(float(x), 5) if np.isfinite(x) else ""
                        for x in (*m[i], *edge[i])
                    ],
                    tiers[i],
                    int(wrong[i]) if found[i] else "",
                    int(closer[i]) if found[i] else "",
                ]
            )

    def summary(mask):
        detected = mask & found
        return {
            "total": int(mask.sum()),
            "detected": int(detected.sum()),
            "strict": int((mask & tight).sum()),
            "coarse_inclusive": int((mask & broad).sum()),
            "contour4": int((mask & (edge[:, 1] >= 0.75)).sum()),
            "strict_identities": len(set(identity[mask & tight])),
            "strong_match": int((mask & tight & (closer >= 18)).sum()),
            "median_px": round(float(np.median(m[detected, 0])), 3)
            if detected.any()
            else None,
            "wrong_strict_mean": float(wrong[mask].sum() / 20),
        }

    report = {
        "rules": RULES,
        "task_sha256": str(data["task_sha"]),
        "unique_photos": len(set(data["sha"])),
        "all": summary(view >= 0),
        "splits": {s: summary(split == s) for s in np.unique(split)},
        "views": {str(v): summary(view == v) for v in range(12)},
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["all"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    with np.load(folder / "measurements.npz") as data:
        analyze(dict(data), folder)
