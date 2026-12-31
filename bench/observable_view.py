"""Write a local comparison viewer with full-resolution source and output pixels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from geometry_diffusion import SCENES
from observable import inputs, octaves
from observable_material import render
from observable_score import luma
from transfer_lab import save


def build(root):
    folder = root / "g66"
    assets = folder / "visuals"
    assets.mkdir(exist_ok=True)
    for scene in SCENES:
        save(assets / f"{scene}.png", inputs(root, scene)[0])
    for i, angle in enumerate([0, np.pi / 2, np.pi]):
        _, pictures = render(8, 0.45, angle)
        for k, image in pictures.items():
            save(assets / f"{k}-{i}.png", image)
    records = {}
    for name in ["octaves", "random", "paired", "repeat", "fidelity", "response"]:
        with (folder / "stats" / f"{name}.csv").open() as f:
            records[name] = list(csv.DictReader(f))
    run = folder / "run"
    for row in records["octaves"]:
        scene = row["scene"]
        enc = "" if row["encoding"] == "mono" else "color"
        k = int(row["band"])
        key = f"{scene}-b{k}{enc}"

        def difference(suffix, key=key, scene=scene, enc=enc, k=k):
            delta = luma(run / f"{key}{suffix}.png") - luma(
                run / f"{scene}-base{enc}{suffix}.png"
            )
            return octaves(delta)[k]

        x = difference("")
        y = difference("-" + row["seed"])
        basis = np.stack([x, *np.gradient(x)]).reshape(3, -1)
        basis -= basis.mean(axis=1, keepdims=True)
        fit = (
            np.linalg.pinv(basis @ basis.T, hermitian=True)
            @ (basis @ y.ravel())
            @ basis
        ).reshape(y.shape)
        save(assets / f"{key}.png", np.clip(0.5 + x / 0.15, 0, 1))
        # One shared contrast scale for the response and its projection.
        scale = 6 * max(y.std(), 1e-8)
        for name, v in [("response", y), ("fit", fit)]:
            save(
                assets / f"{key}-{row['seed']}-{name}.png",
                np.clip(0.5 + v / scale, 0, 1),
            )
    page = Path(__file__).with_suffix(".html").read_text()
    (folder / "index.html").write_text(
        page.replace("MEASUREMENTS", json.dumps(records))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
