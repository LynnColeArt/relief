"""Make a self-contained cross-section viewer and paired map exports."""

import argparse
import base64
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from basin_data import dual_tiles, reference
from basin_graph import standard
from diffusion_score import smooth
from dual_lab import infer
from dual_scale import splits
from s0 import export, nodes


def encode(data):
    return base64.b64encode(data).decode()


def build(src):
    dest = src / "maps"
    dest.mkdir(exist_ok=True)
    m = nodes()
    records = {}
    for key, _, _ in dual_tiles():
        path = src / (key + ".jpg")
        maps, r, d, f, _, _ = infer(cv.imread(str(path))[:, :, ::-1] / 255.0)
        maps["split"] = dict(splits(maps))["dual"]
        maps["target"] = smooth(reference(src, key), 2)
        row = {
            "photo": encode(path.read_bytes()),
            "trace": encode(r.astype(np.uint8) + 2 * d.astype(np.uint8)),
            "forks": f[:, 0, :2].tolist(),
        }
        for name in ("base", "base_stream", "dual", "fusion", "split", "target"):
            z = np.clip(0.5 + 0.185 * standard(maps[name]), 0, 1)
            row[name] = encode(np.rint(255 * z).astype(np.uint8))
            if name in ("split", "fusion", "base_stream"):
                export(m, dest / f"{key}-{name}", 1 - z)
        records[key] = row
    page = Path(__file__).with_suffix(".html").read_text()
    (src / "watersheds.html").write_text(page.replace("RECORDS", json.dumps(records)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    build(p.parse_args().src)
