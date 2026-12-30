"""Local peak contour support and distractor check at 512 px width."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from chroma_lab import rgb
from depth_response import check_graph
from diffusion_score import smooth
from identity_score import write
from peak_lab import PROMPTS, SEEDS, arms_for

# Approximate major summits on the resized sources, left to right.
PEAKS = {
    "cime": [(126, 71), (233, 47), (319, 93)],
    "fuji": [(245, 80)],
    "horn": [(239, 8)],
    "sisters": [(136, 134), (243, 130), (371, 116)],
}


def edges(a):
    gy, gx = np.gradient(smooth(a, 1.3), axis=(0, 1))
    power = np.sqrt((gx**2 + gy**2).sum(axis=2))
    return cv.dilate(power.astype("f"), np.ones((5, 5), np.uint8)) > 0.12


def support(edge, y, x):
    cols = np.arange(max(0, x - 36), min(len(y), x + 37))
    cols = cols[y[cols] + 32 < len(edge)]
    if not len(cols):
        raise ValueError("No room for displaced trace")
    rows = y[cols]
    return edge[rows, cols].mean(), edge[rows + 32, cols].mean()


def report(folder, out):
    allowed = {
        f"{s}-{k}.png"
        for s in PROMPTS
        for k in ("auto", "fixed", "color", "slope", "shift", "recal", "mass", "tint")
    }
    for p in folder.glob("*.json"):
        check_graph(json.loads(p.read_text())["prompt"][2], allowed)
    rows = []
    for scene, pts in PEAKS.items():
        y = np.loadtxt(folder / f"{scene}.txt", dtype=int)
        for seed in SEEDS:
            for arm in arms_for(scene, seed):
                a = rgb(folder / f"{scene}-{arm}-{seed}.png")
                edge = edges(a)
                for i, (x, t) in enumerate(pts, 1):
                    hit, inside = support(edge, y, x)
                    rows.append(
                        {
                            "scene": scene,
                            "seed": seed,
                            "arm": arm,
                            "peak": i,
                            "x": x,
                            "y": t,
                            "trace_y": y[x],
                            "support": hit,
                            "inside": inside,
                        }
                    )
    write(out, rows)
    for arm in sorted({r["arm"] for r in rows}):
        data = [r for r in rows if r["arm"] == arm]
        print(
            arm,
            len(data),
            np.mean([[r["support"], r["inside"]] for r in data], 0).round(3),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    report(a.folder, a.out)
