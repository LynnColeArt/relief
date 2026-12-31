"""Build the offline G70–73 viewer, including the relevant G66 references."""

import argparse
import csv
import json
import shutil
from pathlib import Path

from bandwidth_lab import native_input
from geometry_diffusion import SCENES
from observable import inputs
from resolution_lab import PROBES, SEED
from transfer_lab import save


def build(root):
    folder = root / "g70"
    data = {}
    for name in ("scaling", "fidelity", "regions", "curve"):
        with (folder / "stats" / f"{name}.csv").open() as f:
            data[name] = list(csv.DictReader(f))
    old = folder / "reference"
    old.mkdir(exist_ok=True)
    for scene in SCENES:
        shape = tuple(2 * i for i in inputs(root, scene)[1].shape)
        save(old / f"{scene}.png", native_input(root, scene, shape))
        for key in ("uniform", *(k for pair in PROBES.values() for k in pair)):
            for c in ("", "color"):
                for suffix in ("", f"-{SEED}"):
                    f = root / "g66/run" / f"{scene}-{key}{c}{suffix}.png"
                    shutil.copyfile(f, old / f.name)
    page = Path(__file__).with_suffix(".html").read_text()
    (folder / "index.html").write_text(page.replace("MEASUREMENTS", json.dumps(data)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
