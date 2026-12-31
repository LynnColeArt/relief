"""Offline inspector with registered error marks and skyline traces."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from bandwidth_lab import native_input
from geometry_diffusion import SCENES
from observable import inputs
from transfer_lab import save


def build(root):
    folder = root / "g78"
    data = {}
    for name in ["series", "sky", "peaks"]:
        with (folder / f"{name}.csv").open() as f:
            data[name] = list(csv.DictReader(f))
    for s in SCENES:
        shape = tuple(n * 2 for n in inputs(root, s)[1].shape)
        save(folder / "run" / f"{s}-source.png", native_input(root, s, shape))
    marks = {}
    for f in (folder / "run").glob("library-*.npz"):
        with np.load(f) as d:
            xy, kept, extra = d["xy"], d["kept"], d["extra"]
            marks[f.stem] = [xy[kept & extra].tolist(), xy[~kept].tolist()]
    data["marks"] = marks
    data["traces"] = {}
    for f in (folder / "sky").glob("*.npz"):
        with np.load(f) as d:
            data["traces"][f.stem] = [d["trace"].tolist(), d["target"].tolist()]
    if len(marks) != 52 or len(data["series"]) != 208 or len(data["traces"]) != 24:
        raise ValueError("Incomplete registration series")
    template = Path(__file__).with_suffix(".html").read_text()
    (folder / "index.html").write_text(
        template.replace("MEASUREMENTS", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
