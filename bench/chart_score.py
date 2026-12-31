"""Evaluate G62–65 against external elevations after image-only estimation."""

import argparse
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np
from basin_data import coordinate_tiles, ownership_tiles, reference
from basin_eval import alignment, scores
from basin_graph import network, standard
from diffusion_score import smooth
from dual_lab import flanks, interpolate
from flank_spans import spans
from identity_score import write
from s0 import nodes
from terrain_chart import fine, harmonic, natural, recover


def profile(u):
    return standard(smooth(u * u * (3 - 2 * u), 3))


def run(root):
    out = root / "g62/stats"
    out.mkdir(parents=True, exist_ok=True)
    node = nodes()
    rows, probes, manifest = [], [], []
    for split, src, tiles in [
        ("fresh", root / "g62/data", coordinate_tiles()),
        ("repeat", root / "g58/data", ownership_tiles()),
    ]:
        for key, x, y in tiles:
            tag = {"split": split, "site": key}
            path = src / (key + ".jpg")
            rgb = cv.imread(str(path))[:, :, ::-1] / 255.0
            base, r, d, rep, u, _v, good, interior, k, cost, chart = recover(rgb)
            n = natural(node, rgb)
            native = fine(n)
            fields = {
                "natural": n,
                "base": base,
                "distance": interpolate(r, d),
                "sections": spans(r, d)[1],
                "open": profile(harmonic(r, d)),
                "chart": chart,
                "base_detail": base + 0.25 * native,
                "combined": chart + 0.25 * native,
            }
            for ratio in (1.0, 0.25, 4.0):
                fields[str(ratio)] = profile(
                    u if ratio == k else harmonic(rep, d, ratio)
                )
            fields["selected"] = fields[str(k)]
            z = smooth(reference(src, key), 2)
            high = network(-z).channel
            low = network(z).channel
            manifest.append(
                dict(
                    **tag,
                    x=x,
                    y=y,
                    jpg=sha256(path.read_bytes()).hexdigest(),
                    png=sha256((src / (key + ".png")).read_bytes()).hexdigest(),
                )
            )
            measure = flanks(z, high)
            fields["known_distance"] = interpolate(high, low)
            fields["known_chart"] = profile(harmonic(high, low))
            probes.append(
                dict(
                    **tag,
                    ratio=k,
                    isotropic=cost[0],
                    vertical=cost[1],
                    horizontal=cost[2],
                    accepted=good.sum() / max(interior.sum(), 1),
                    added=(rep & ~r).sum(),
                    before=alignment(r, high),
                    after=alignment(rep, high),
                )
            )
            for arm, field in fields.items():
                a = native[12:-12, 12:-12].ravel()
                b = fine(field)[12:-12, 12:-12].ravel()
                rows.append(
                    dict(
                        **tag,
                        arm=arm,
                        detail=np.corrcoef(a, b)[0, 1],
                        gain=np.dot(a, b) / np.dot(a, a),
                        **scores(field, z),
                        **measure(field),
                    )
                )
            print(key, k, flush=True)
        for file, data in [
            ("inputs", manifest),
            ("geometry", rows),
            ("selection", probes),
        ]:
            write(out / (file + ".csv"), data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
