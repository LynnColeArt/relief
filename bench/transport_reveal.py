"""Withhold target RGB from both generation and post-transfer during reveal."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from identity_score import corr, hp, write
from transport_lab import SEEDS, byte, execute, experiment, geometry
from transport_score import gather, gray, inject, load, masks


def initialize(values, known, owner):
    # No target RGB, including for the newly exposed cloth.
    result = np.full_like(values, 0.35)
    for label in [1, 2]:
        surface = owner == label
        result[surface] = values[surface & known].mean(0)
    result[known] = values[known]
    return result


def run(out, server):
    folder = out / "run"
    images = {p: load(folder, p + "-appearance") for p in ("cover", "rest")}
    owner = geometry("reveal")[0]
    paths = {"recent": ["cover"], "archive": ["cover", "rest"]}
    inputs = {}
    for name, history in paths.items():
        values, known = gather(images, "reveal", history)
        inputs[name] = (values, known)
        cv.imwrite(str(folder / f"{name}.png"), byte(initialize(values, known, owner)))
    rows = []
    for seed in SEEDS:
        graph = experiment("reveal", seed)
        for node in graph.values():
            args = node["inputs"]
            for old, new in [("base", "recent"), ("appearance", "archive")]:
                if args.get("image") == f"reveal-{old}.png":
                    args["image"] = new + ".png"
                if args.get("filename_prefix") == f"transport/reveal-{old}-{seed}":
                    args["filename_prefix"] = f"transport/{new}-{seed}"
        (folder / f"withheld-{seed}.json").write_text(json.dumps(graph, indent=2))
        if server:
            execute(server, graph, folder)
        for name, (values, known) in inputs.items():
            sampled = load(folder, f"{name}-{seed}")
            restored = inject(sampled, values, known, owner)
            cv.imwrite(str(folder / f"{name}-post-{seed}.png"), byte(restored))
            assert np.array_equal(sampled[~known], restored[~known])
            truth = hp(gray(load(folder, "reveal-appearance")))
            for area, region in masks("reveal").items():
                for stage, a in [
                    ("init", load(folder, name)),
                    ("sampled", sampled),
                    ("post", restored),
                ]:
                    rows.append(
                        {
                            "seed": seed,
                            "method": name,
                            "stage": stage,
                            "area": area,
                            "coverage": known[region].mean(),
                            "correlation": corr(truth[region], hp(gray(a))[region]),
                        }
                    )
    write(out / "withheld.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    run(args.out, args.server)
