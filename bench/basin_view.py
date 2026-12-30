"""Build a self-contained drainage comparison and native spectral exports."""

import argparse
import base64
import json
from io import BytesIO
from pathlib import Path

import cv2 as cv
import numpy as np
from basin_data import reference, tiles
from basin_eval import scores
from basin_graph import network, reconstruct, standard
from basin_light import hypotheses
from diffusion_score import smooth
from PIL import Image
from s0 import export, nodes


def build(folder):
    out = folder / "export"
    out.mkdir(exist_ok=True)
    node = nodes()

    def encode(a):
        b = BytesIO()
        Image.fromarray(a).save(b, format="PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

    def norm(z):
        return np.clip(0.5 + 0.195 * standard(z), 0, 1)

    def graph(n):
        f = n.receiver
        r, c = np.indices(f.shape)
        idx = 3 * (f // 256 - r + 1) + (f % 256 - c + 1)
        data = idx + 16 * n.channel + 32 * n.junction + 64 * n.divide
        return base64.b64encode(data.astype(np.uint8).tobytes()).decode()

    def layer(z, t):
        return {
            "map": encode(np.rint(norm(z) * 255).astype("uint8")),
            "rho": round(float(scores(z, t)["rho"]), 3),
        }

    records = {}
    for key, x, y in tiles():
        a = cv.imread(str(folder / (key + ".jpg")), 0) / 255.0
        estimate = hypotheses(a)["local"]
        network_a = network(smooth(estimate, 2))
        derived = reconstruct(network_a)
        t = smooth(reference(folder, key), 2)
        network_t = network(t)
        known = reconstruct(network_t)
        record = {
            "graph": [graph(network_a), graph(network_t)],
            "photo": "data:image/jpeg;base64,"
            + base64.b64encode((folder / (key + ".jpg")).read_bytes()).decode(),
            "location": [x, y],
        }
        for label, m in [
            ("estimate", estimate),
            ("full", derived["full"]),
            ("lines", derived["lines"]),
            ("distance", derived["length"]),
            ("target", t),
            ("refFull", known["full"]),
            ("refLines", known["lines"]),
            ("refDistance", known["length"]),
        ]:
            record[label] = layer(m, t)
            if label in ("estimate", "full"):
                export(node, out / f"{key}-{label}", 1 - norm(m))
        records[key] = record
    template = Path(__file__).with_suffix(".html").read_text()
    (folder / "drainage.html").write_text(
        template.replace("RECORDS", json.dumps(records))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    build(p.parse_args().folder)
