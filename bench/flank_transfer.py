"""Audit saved workflows and score oblique transfer against source silhouettes."""

import argparse
import json
from pathlib import Path

import numpy as np
from chroma_lab import rgb
from depth_response import check_graph
from fixed_diffusion import SEEDS
from flank_photos import ARMS
from identity_score import write
from peak_lab import PROMPTS
from peak_score import edges
from volume_score import sample
from volume_shape import extrema


def audit(run, arms=ARMS):
    allowed = {f"{s}-{k}.png" for s in PROMPTS for k in arms}
    expected = {f"{s}-{k}-{seed}" for s in PROMPTS for k in arms for seed in SEEDS}
    found = set()
    for f in run.glob("*.json"):
        record = json.loads(f.read_text())
        graph = record["prompt"][2]
        check_graph(graph, allowed)
        for node in graph.values():
            if node["class_type"] == "SaveImage":
                key = Path(node["inputs"]["filename_prefix"]).name
                if not key.endswith("-map"):
                    found.add(key)
    if found != expected:
        raise ValueError(expected ^ found)
    for name in allowed:
        path = run / name
        # This ComfyUI build re-saves L-mode controls one code darker.
        delta = np.rint(255 * (rgb(path) - rgb(run / (path.stem + "-map.png"))))
        if delta.any() and (name.endswith("color.png") or not (delta == 1).all()):
            raise ValueError(f"Unexpected map transformation: {name}")


def score(run, arms=ARMS):
    audit(run, arms)
    rows = []
    for scene in PROMPTS:
        meta = np.load(run / f"{scene}.npz")
        y = meta["y"].astype(int)
        top = meta["top"]
        peaks, saddles = extrema(y)
        for seed in SEEDS:
            for arm in arms:
                path = run / f"{scene}-{arm}-{seed}.png"
                a = rgb(path)
                e = edges(a)
                x = np.arange(len(y))
                row = np.arange(len(e))[:, None]
                valid = (row > y + 5) & (row < top - 4)
                cols = x[y + 32 < len(e)]
                control = rgb(run / f"{scene}-{arm}.png")
                baseline = "axiscolor" if arm.endswith("color") else "axis"
                changed = (control != rgb(run / f"{scene}-{baseline}.png")).any(2)
                if changed[(row <= y + 3) | (row >= top - 3)].any():
                    raise ValueError("silhouette change")

                def points(indices, e=e, y=y):
                    hits = [sample(e, y, k)[0] for k in indices if y[k] + 32 < len(e)]
                    return np.mean(hits) if hits else ""

                rows.append(
                    {
                        "scene": scene,
                        "seed": seed,
                        "arm": arm,
                        "changed": changed.mean(),
                        "skyline": e[y, x].mean(),
                        "displaced": e[y[cols] + 32, cols].mean(),
                        "peak": points(peaks),
                        "saddle": points(saddles),
                        "interior": e[valid].mean(),
                    }
                )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    write(root / "stats/transfer.csv", score(root / "run"))
