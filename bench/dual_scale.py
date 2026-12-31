"""Exploratory split between broad drainage relief and paired local detail."""

import argparse
from pathlib import Path

import cv2 as cv
from basin_data import dual_tiles, reference
from basin_eval import scores
from basin_graph import network
from diffusion_score import smooth
from dual_lab import flanks, infer
from identity_score import write


def splits(maps):
    anchor = maps["base_stream"]
    for name in ("ridge", "stream", "dual", "shift_ridge", "shift_stream"):
        detail = maps[name] - smooth(maps[name], 12)
        yield name, anchor + 0.4 * detail


def evaluate(src, out):
    rows = []
    for key, _, _ in dual_tiles():
        rgb = cv.imread(str(src / (key + ".jpg")))[:, :, ::-1] / 255.0
        maps, *_ = infer(rgb)
        z = smooth(reference(src, key), 2)
        measure = flanks(z, network(-z).channel)
        for method, v in splits(maps):
            rows.append(dict(site=key, method=method, **scores(v, z), **measure(v)))
    write(out / "split.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    evaluate(args.src, args.out)
