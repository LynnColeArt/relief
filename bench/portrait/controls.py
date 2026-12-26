"""Evaluate the frozen screen against known mismatches on held-out identities."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from measure import contour
from screen import metrics, passes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with np.load(args.out / "measurements.npz") as archive:
        a = dict(archive)
    keys, split, src, photo, edge = [
        a[k] for k in ("key", "split", "source", "photo", "edge")
    ]
    ids = np.flatnonzero(
        (split == "test") & (a["source_count"] == 1) & (a["photo_count"] == 1)
    )
    views = np.array([int(k[-2:]) for k in keys])
    rng = np.random.default_rng(241)
    other = ids.copy()
    competitors = np.empty((20, len(ids)), int)
    for v in np.unique(views[ids]):
        j = np.flatnonzero(views[ids] == v)
        if len(j) < 2:
            raise ValueError("not enough matched views")
        ordering = rng.permutation(j)
        other[ordering] = ids[np.roll(ordering, 1)]
        for i in range(20):
            ordering = rng.permutation(j)
            competitors[i, ordering] = ids[np.roll(ordering, 1)]
    assert np.all(other != ids) and np.all(views[other] == views[ids])
    wrong = []
    shifted = []
    for i, j in zip(ids, other, strict=True):
        target = cv2.imread(
            str(args.data / "flame-comfy-dn-full-v1" / (keys[i] + "-photo.png"))
        )

        def mask(k):
            return cv2.imread(
                str(args.data / "flame-comfy-dns-1000-v2" / (k + "-mask.png")), 0
            )

        wrong.append(contour(mask(keys[j]), target))
        shifted.append(contour(np.roll(mask(keys[i]), 8, axis=1), target))
    result = {}
    for name, s, e in [
        ("matched", src[ids], edge[ids]),
        ("wrong_identity", src[other], np.asarray(wrong)),
        ("shift_8px", src[ids] + [8, 0], np.asarray(shifted)),
    ]:
        m = metrics(s, photo[ids])
        screen = passes(m, e, "strict")
        wins = sum(m[:, 0] < metrics(src[c], photo[ids])[:, 0] for c in competitors)
        result[name] = {
            "n": len(ids),
            "strict": int(screen.sum()),
            "shortlist": int((screen & (wins >= 18)).sum()),
        }
    print(result)
    (args.out / "controls.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
