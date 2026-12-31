"""Standalone cross-section and fixed-seed comparison."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from flank_control import profiles
from flank_lab import proximity, route, screened
from flank_spans import spans


def curves():
    z, r, d, _ = profiles(36)
    dv, _ = proximity(d)
    dr, _ = proximity(r)
    t = dv / np.maximum(1, dr + dv)
    nearest = screened(t * t * (3 - 2 * t))
    v, _ = route(d, r, np.zeros_like(z), True)
    a, _ = route(r, d, np.zeros_like(z), True)
    t = v / np.maximum(1, a + v)
    _, u = spans(r, d)
    return np.round(
        [z, nearest, screened(t * t * (3 - 2 * t)), screened(u)], 5
    ).tolist()


def build(root):
    assets = {
        p.stem: base64.b64encode(p.read_bytes()).decode()
        for p in (root / "run").glob("*.png")
        if not p.stem.endswith("-map")
    }
    template = Path(__file__).with_suffix(".html").read_text()
    (root / "mountainsides.html").write_text(
        template.replace("PROFILES", json.dumps(curves())).replace(
            "IMAGES", json.dumps(assets)
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
