"""Test pose recovery at material points, including quantization and depth noise."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from identity_score import write
from material_tracking import discover, layers, read_depths
from persistence import TRACK
from transport_lab import SEEDS, geometry
from transport_score import gray, load, project, visible


def trials(depths):
    # Fractional translations and rotations prevent integer pixel alignment
    # from favoring the coarse baseline.
    yield "sequence", TRACK, depths
    rng = np.random.default_rng(1701)
    for i in range(6):
        track = [TRACK[0]]
        for cx, cy, k, sx, sy, a in TRACK[1:]:
            dx, dy, rx, ry = rng.uniform(-0.5, 0.5, 4)
            track.append(
                (cx + dx, cy + dy, k, sx + rx, sy + ry, a + rng.uniform(-2.5, 2.5))
            )
        clean = [np.rint(255 * geometry(p)[1]) for p in track]
        for noise in (0, 1):
            yield (
                f"jitter{i}-noise{noise}",
                track,
                [
                    np.clip(np.rint(d + rng.normal(0, noise, d.shape)), 0, 255).astype(
                        "uint8"
                    )
                    for d in clean
                ],
            )


def evaluate(depths, out):
    rows = []
    for trial, track, d in trials(depths):
        coarse, fine = discover(d)
        first = geometry(track[0])[0]
        for t in range(1, len(track)):
            owner, _, sheet, stone, *_ = geometry(track[t])
            ref = project(sheet, stone, owner, track[0])
            seen = visible(first, owner, ref)
            for mode, poses in [("coarse", coarse), ("refined", fine)]:
                _, _, u, v, *_ = geometry(poses[t])
                ids = layers(d[t])
                uv = project(u, v, ids, poses[0])
                err = np.linalg.norm(uv - ref, axis=-1)
                ok = visible(layers(d[0]), ids, uv)
                for label in [1, 2]:
                    region = (owner == label) & seen
                    invalid = (owner == label) & ~seen
                    a = err[region]
                    rows.append(
                        {
                            "trial": trial,
                            "frame": t,
                            "method": mode,
                            "layer": label,
                            "n": len(a),
                            "median": np.median(a),
                            "p95": np.quantile(a, 0.95),
                            "under1": (a < 1).mean(),
                            "accepted": ok[region].sum(),
                            "false_accept": ok[invalid].sum(),
                            "unseen": invalid.sum(),
                        }
                    )
    write(out / "coordinates.csv", rows)


def sparse(folder, out):
    """Unguided RGB keypoint retrieval. Labels and poses enter only scoring."""
    sift = cv.SIFT_create(contrastThreshold=0.015)

    def detect(im):
        return sift.detectAndCompute(np.rint(255 * gray(im)).astype("uint8"), None)

    kp, desc = detect(load(folder, "initial"))
    rows = []
    for seed in SEEDS:
        for t, pose in enumerate(TRACK[1:], 1):
            owner, _, sheet, stone, *_ = geometry(pose)
            ref = project(sheet, stone, owner, TRACK[0])
            seen = visible(geometry(TRACK[0])[0], owner, ref)
            for arm in ("previous", "anchor", "estimated"):
                points, d = detect(load(folder, f"{seed}-{t}-{arm}"))
                good = [
                    m
                    for m, n in cv.BFMatcher().knnMatch(d, desc, k=2)
                    if m.distance < 0.75 * n.distance
                ]
                for label in (1, 2):
                    matches = []
                    for match in good:
                        x, y = np.rint(points[match.queryIdx].pt).astype(int)
                        if owner[y, x] == label:
                            error = np.linalg.norm(
                                np.asarray(kp[match.trainIdx].pt) - ref[y, x]
                            )
                            matches.append(seen[y, x] and error <= 3)
                    rows.append(
                        {
                            "seed": seed,
                            "frame": t,
                            "arm": arm,
                            "layer": label,
                            "accepted": len(matches),
                            "correct": sum(matches),
                        }
                    )
    write(out / "rgb_matches.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--rgb", action="store_true")
    args = p.parse_args()
    if args.rgb:
        sparse(args.out / "run", args.out)
    else:
        evaluate(read_depths(args.out / "run"), args.out)
