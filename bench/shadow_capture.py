"""Score a locked-camera series using independent solo-caster references."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from cast_lab import save
from multi_shadow import assign, fit, intervene, score


def evaluate(folder, ratio=0.65):
    def read(name):
        im = cv.imread(str(folder / (name + ".png")), cv.IMREAD_UNCHANGED)
        if im is None or im.ndim != 2 or im.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"Expected linear grayscale PNG for {name}")
        return im.astype("f") / np.iinfo(im.dtype).max

    empty = read("empty")
    names = sorted(p.stem[5:] for p in folder.glob("mask_*.png"))
    if len(names) < 2:
        raise ValueError("Supply two or more mask_NAME.png files")

    def frame(name):
        a = read(name)
        if a.shape != empty.shape:
            raise ValueError(f"Unregistered dimensions for {name}")
        return a

    objects = np.array([frame("mask_" + name) > 0.5 for name in names])
    if not objects.any((1, 2)).all():
        raise ValueError("Object silhouette is empty")
    visible = (empty > 0.02) & (empty < 0.99) & ~objects.any(0)

    def shadow(name):
        return visible & (frame(name) < ratio * empty)

    obs = shadow("full")
    model, _ = fit(objects, obs)
    methods = assign(objects, obs, model)
    removals = np.array([shadow("without_" + name) for name in names])
    methods.update(intervene(obs, removals, model))
    truth = np.array([shadow("solo_" + name) for name in names])
    return [
        dict(scene=folder.name, case="physical", method=name, **score(pred, truth))
        for name, pred in methods.items()
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    save(args.csv, evaluate(args.folder))
