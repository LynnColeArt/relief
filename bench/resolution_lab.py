"""G70. Double sampling density while preserving the G66 scene frequencies."""

import argparse
from pathlib import Path

from depth_response import check_graph
from fixed_diffusion import SEEDS, execute
from geometry_diffusion import SCENES, build
from observable import inputs, maps, normalize, octaves
from observable_random import random_pattern
from s0 import nodes
from scipy.fft import dctn, idctn
from terrain_chart import natural

SEED = SEEDS[-1]
PROBES = {"natural": ("raise", "lower"), "random": ("plus", "minus")}


def double(x):
    # Keep DCT mode indices and physical contrast at twice the sample density.
    c = dctn(x, norm="ortho")
    return 2 * idctn(c, s=tuple(2 * n for n in x.shape), norm="ortho")


def submit(out, server, scene, shape, arms):
    if not server or all((out / f"{scene}-{a}-{SEED}.png").exists() for a in arms):
        return
    h, w = shape
    graph = build(scene, SEED, w, h, arms)
    check_graph(graph, {f"{scene}-{a}.png" for a in arms})
    print(scene, shape, arms, flush=True)
    execute(server, graph, out)


def run(root, server):
    out = root / "g70/run"
    out.mkdir(exist_ok=True, parents=True)
    node = nodes()
    for kind, (pos, neg) in PROBES.items():
        for i, scene in enumerate(SCENES):
            a, base = inputs(root, scene)
            pattern = (
                random_pattern(base.shape, 6690 + i)
                if kind == "random"
                else sum(normalize(b, 0.01) for b in octaves(natural(node, a)).values())
            )
            fields = {
                "hi" + pos: double(base + pattern),
                "hi" + neg: double(base - pattern),
            }
            maps(node, out, scene, fields)
            submit(
                out,
                server,
                scene,
                fields["hi" + pos].shape,
                tuple(k + c for c in ("", "color") for k in fields),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    run(args.root, args.server)
