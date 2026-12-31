"""Standalone control viewer and paired-generation gallery."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from chart_controls import shape
from flank_lab import screened
from flank_spans import spans
from terrain_chart import along, harmonic


def encode(a):
    return base64.b64encode(a).decode()


def controls():
    records = {}
    for kind in ("wave", "bend", "branch"):
        z, r, d, mask, q = shape(kind, 25)
        for gap in (0, 6, 14):
            anchors = r & (abs(q) >= gap)
            u = harmonic(anchors, d)
            v, good, _ = along(u, anchors | d)
            fields = [z, screened(spans(anchors, d)[1]), screened(u * u * (3 - 2 * u))]
            grid = np.zeros_like(z, dtype=np.uint8)
            for a in (u, v):
                dy, dx = np.gradient(a)
                grid[good & (abs(a * 8 - np.rint(a * 8)) < np.hypot(dy, dx) * 3)] = 1
            grid[anchors] = 2
            grid[d] = 3
            layers = [np.rint(255 * f.clip(0, 1)).astype("uint8") for f in fields]
            records[kind + str(gap)] = [
                encode(x) for x in [*layers, grid, mask.astype("uint8")]
            ]
    return records


def images(root):
    for scene in ("field", "fuji", "horn", "cime", "sisters"):
        for method in ("axis", "chart", "both", "split", "detail"):
            for suffix in ("", "color"):
                name = scene + "-" + method + suffix
                yield root / "g62/run" / (name + ".png")
                folder = {"axis": "g58/run", "split": "g62/split"}.get(
                    method, "g62/run"
                )
                for seed in (1701, 6019, 23887):
                    yield root / folder / f"{name}-{seed}.png"


def build(root):
    assets = {p.stem: encode(p.read_bytes()) for p in images(root)}
    page = Path(__file__).with_suffix(".html").read_text()
    (root / "g62/coordinates.html").write_text(
        page.replace("CONTROLS", json.dumps(controls())).replace(
            "GALLERY", json.dumps(assets)
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
