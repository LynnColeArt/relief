"""Alignment at individual extrema, displaced reference, and Fuji sky audit."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from chroma_lab import rgb
from depth_response import check_graph
from fixed_diffusion import SEEDS
from identity_score import write
from peak_score import edges
from volume_lab import NEW, SCENES, arms_for
from volume_shape import extrema


def upper_line(g, y):
    # Look for a second long edge well above the assigned mountain.
    edge = cv.Canny(cv.GaussianBlur(g, (5, 5), 1), 25, 70)
    edge[np.arange(len(g))[:, None] >= y - 18] = 0
    lines = cv.HoughLinesP(edge, 1, np.pi / 180, 22, minLineLength=25, maxLineGap=5)
    if lines is None:
        return 0.0
    start, end = np.split(lines.reshape(-1, 4), 2, axis=1)
    return np.linalg.norm(start - end, axis=1).max()


def sample(edge, y, x):
    cols = np.arange(max(0, x - 16), min(len(y), x + 17))
    cols = cols[y[cols] + 32 < len(edge)]
    if not len(cols):
        raise ValueError("Missing displaced contour")
    rows = y[cols]
    return edge[rows, cols].mean(), edge[rows + 32, cols].mean()


def report(run, old, out):
    allowed = {
        f"{s}-{a}.png"
        for s in SCENES
        for a in (
            "mass",
            "flow",
            "broad",
            "axis",
            "round",
            "color",
            "tint",
            "sky",
            "land",
            "layers",
            "marked",
        )
    }
    generated = set()
    for p in run.glob("*.json"):
        graph = json.loads(p.read_text())["prompt"][2]
        check_graph(graph, allowed)
        for node in graph.values():
            if node["class_type"] == "SaveImage":
                name = Path(node["inputs"]["filename_prefix"]).name
                if not name.endswith("-map"):
                    generated.add(name)
    points = []
    audit = []
    for scene in SCENES:
        y = np.loadtxt(run / f"{scene}.txt", dtype=int)
        for seed in SEEDS:
            arms = arms_for(scene, seed)
            if scene == "fuji":
                arms += ["land", "sky"]
            if scene == "lake":
                arms += ["layers", "marked"]
            for key in arms:
                generated.remove(f"{scene}-{key}-{seed}")
            if scene not in NEW:
                if (run / f"{scene}-mass.png").read_bytes() != (
                    old / f"{scene}-mass.png"
                ).read_bytes():
                    raise ValueError("Changed baseline")
                arms += ["mass"]
            if scene == "fuji":
                arms += ["clear", "previous"]
            for key in arms:
                folder = (
                    old
                    if scene not in NEW and key in ("mass", "previous", "clear")
                    else run
                )
                label = "tint" if key == "previous" else key
                p = folder / f"{scene}-{label}-{seed}.png"
                a = rgb(p)
                if np.median(y) < 0.1 * len(a):
                    continue
                if scene == "fuji":
                    length = upper_line(cv.imread(str(p), 0), y)
                    audit.append(
                        {
                            "seed": seed,
                            "arm": key,
                            "line": length,
                            "flag": int(length >= 70),
                        }
                    )
                e = edges(a)
                for kind, xs in zip(("peak", "saddle"), extrema(y)):
                    for x in xs:
                        hit, inside = sample(e, y, x)
                        points.append(
                            {
                                "scene": scene,
                                "seed": seed,
                                "arm": key,
                                "type": kind,
                                "x": x,
                                "y": y[x],
                                "hit": hit,
                                "inside": inside,
                            }
                        )
    if generated:
        raise ValueError(generated)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "points.csv", points)
    write(out / "fuji.csv", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    report(a.run, a.old, a.out)
