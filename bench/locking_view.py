"""Assemble an offline composition and detail comparison."""

import argparse
import csv
import json
import shutil
from pathlib import Path

from bandwidth_lab import native_input
from geometry_diffusion import SCENES
from locking_lab import ENC, shape_at
from locking_score import free_name
from observable import inputs
from transfer_lab import save


def build(root):
    folder = root / "g74"
    refs = folder / "reference"
    refs.mkdir(exist_ok=True)
    for s in SCENES:
        shape = shape_at(inputs(root, s)[1].shape, 1536)
        save(refs / f"{s}.png", native_input(root, s, shape))
        for c in ENC:
            name = free_name(s, c)
            shutil.copyfile(root / "g70/run" / name, refs / name)
    data = {}
    for name in ("scores", "guided", "grid"):
        with (folder / f"{name}.csv").open() as f:
            data[name] = list(csv.DictReader(f))
    if tuple(map(len, data.values())) != (144, 16, 64):
        raise ValueError({k: len(v) for k, v in data.items()})
    page = Path(__file__).with_suffix(".html").read_text()
    (folder / "index.html").write_text(page.replace("MEASUREMENTS", json.dumps(data)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
