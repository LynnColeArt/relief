"""Test the gap between soft penalties and strict divide crossings."""

import argparse
from pathlib import Path

import cv2 as cv
from basin_data import dual_tiles, ownership_tiles, reference
from basin_eval import scores
from basin_graph import network, standard
from diffusion_score import smooth
from dual_lab import flanks
from flank_lab import estimate, route, screened, section
from flank_score import accuracy, probes
from identity_score import write


def test(root):
    rows = []
    for split, src, tiles in [
        ("repeat", root / "g54", dual_tiles()),
        ("fresh", root / "g58/data", ownership_tiles()),
    ]:
        for key, _, _ in tiles:
            rgb = cv.imread(str(src / (key + ".jpg")))[:, :, ::-1] / 255.0
            maps, r, d, *_ = estimate(rgb)
            base = maps["local"]
            v, owner = route(d, r, base, True)
            a, _ = route(r, d, -base, True)
            field = base + 0.4 * standard(screened(section(a, v)))
            z = smooth(reference(src, key), 2)
            water = network(z)
            high = network(-z).channel
            points, target, _ = probes(z, high, water)
            side, pair = accuracy(owner, points, target)
            _, known = route(water.channel, high, standard(z), True)
            _, known_pair = accuracy(known, points, target)
            rows.append(
                dict(
                    split=split,
                    site=key,
                    owner_side=side,
                    pair=pair,
                    known_pair=known_pair,
                    **scores(field, z),
                    **flanks(z, high)(field),
                )
            )
        write(root / "g58/stats/strict.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    test(p.parse_args().root)
