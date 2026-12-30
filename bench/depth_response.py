"""Score the ridge response without feeding source pixels to ComfyUI."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from channel_checks import RIDGE_X, RIDGE_Y
from depth_sky import ridge
from diffusion_score import gray, smooth
from identity_score import write


def check_graph(workflow, allowed):
    for node in workflow.values():
        kind = node["class_type"]
        args = node["inputs"]
        if kind == "LoadImage" and args["image"] not in allowed:
            raise ValueError(args["image"])
        if kind == "KSampler":
            latent = workflow[args["latent_image"][0]]
            if latent["class_type"] != "EmptyLatentImage" or args["denoise"] != 1:
                raise ValueError("Expected sampling from noise")


def support(y, trace):
    # Broad darkening across the expected skyline. Clouds and trees can
    # satisfy this too, so use visual position readings as a separate check.
    x = np.arange(y.shape[1])
    return (y[trace - 5, x] - y[trace + 5, x] > 0.1).mean()


def report(folder, marks):
    ref = ridge(gray(folder / "field-original.png"))
    arms = [
        "original",
        "up",
        "erase",
        "range",
        "offset",
        "far",
        "lift",
        "dim",
        "side",
        "gamma",
        "spectral",
        "phrases",
        "regions",
        "moved",
        "regions-weights",
        "moved-weights",
    ]
    allowed = {f"field-{a}.png" for a in arms}
    images = set()
    for p in folder.glob("*.json"):
        record = json.loads(p.read_text())
        workflow = record["prompt"][2]
        check_graph(workflow, allowed)
        for node in workflow.values():
            if node["class_type"] == "SaveImage":
                name = Path(node["inputs"]["filename_prefix"]).name
                if not name.endswith("-map"):
                    images.add(name)
    with marks.open() as f:
        visual = {(r["arm"], r["seed"]): r for r in csv.DictReader(f)}
    rows = []
    x = [32, 144, 256, 368, 480]
    truth = np.interp(x, RIDGE_X, RIDGE_Y)
    for name in sorted(images):
        _, arm, seed = name.split("-")
        y = smooth(gray(folder / f"{name}.png"), 1.5)
        row = {
            "arm": arm,
            "seed": seed,
            "day_edge": support(y, ref),
            "raised_edge": support(y, ref - 48),
            "visual_mae": "",
            "bias": "",
            "shape": "",
        }
        if (arm, seed) in visual:
            marks = visual[arm, seed]
            delta = np.array([float(marks[f"x{i}"]) for i in x]) - truth
            if arm in ("lift", "up"):
                delta += 48
            row.update(
                visual_mae=abs(delta).mean(),
                bias=delta.mean(),
                shape=abs(delta - delta.mean()).mean(),
            )
        rows.append(row)
    if not rows or sum(r["visual_mae"] != "" for r in rows) != len(visual):
        raise ValueError("Missing paired outputs")
    write(folder / "response.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("marks", type=Path)
    args = p.parse_args()
    report(args.folder, args.marks)
